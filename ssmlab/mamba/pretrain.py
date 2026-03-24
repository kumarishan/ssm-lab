"""Pretrain the tiny Mamba language model on raw text data sources."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..common.pretrain_data import PackedTokenDataset, load_tinystories_texts, pack_documents, read_local_texts
from ..common.progress import EpochProgress, make_run_rows, print_samples, print_section, summarize_epoch_rows
from ..common.tokenizer import ByteTokenizer, build_tokenizer
from .model import MambaConfig, TinyMambaLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log_message(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrain a tiny Mamba LM on a configured raw-text data source.")
    parser.add_argument("--data-source", type=str, default="tinystories")
    parser.add_argument("--dataset-id", type=str, default="roneneldan/TinyStories")
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--val-split", type=str, default="validation")
    parser.add_argument("--text-file", type=str, default="")
    parser.add_argument("--max-train-stories", type=int, default=20000)
    parser.add_argument("--max-val-stories", type=int, default=2000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="runs/tinystories_mamba3")
    parser.add_argument("--architecture", choices=["mamba2", "mamba3"], default="mamba3")
    parser.add_argument("--tokenizer", choices=["byte", "char"], default="byte")
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-layers", type=int, default=5)
    parser.add_argument("--expand", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--state-dim", type=int, default=16)
    parser.add_argument("--conv-kernel", type=int, default=4)
    parser.add_argument("--mimo-rank", type=int, default=2)
    parser.add_argument("--bc-norm-eps", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--amp", choices=["off", "fp16", "bf16", "auto"], default="auto")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    return parser


def build_datasets(args: argparse.Namespace, tokenizer: ByteTokenizer) -> tuple[PackedTokenDataset, PackedTokenDataset, list[str]]:
    if args.text_file:
        log_message(f"Loading local text corpus from {args.text_file}")
        texts = read_local_texts(args.text_file)
        split_at = max(1, int(0.9 * len(texts)))
        train_texts = texts[:split_at]
        val_texts = texts[split_at:] or texts[:1]
    elif args.data_source == "tinystories":
        cache_dir = args.cache_dir or None
        cache_label = cache_dir or "default"
        log_message(
            "Loading TinyStories train split "
            f"(dataset={args.dataset_id}, split={args.train_split}, max_examples={args.max_train_stories}, "
            f"streaming=True, cache_dir={cache_label})"
        )
        train_texts = load_tinystories_texts(
            split=args.train_split,
            max_examples=args.max_train_stories,
            dataset_id=args.dataset_id,
            streaming=True,
            cache_dir=cache_dir,
        )
        log_message(
            "Loading TinyStories validation split "
            f"(dataset={args.dataset_id}, split={args.val_split}, max_examples={args.max_val_stories}, "
            f"streaming=True, cache_dir={cache_label})"
        )
        val_texts = load_tinystories_texts(
            split=args.val_split,
            max_examples=args.max_val_stories,
            dataset_id=args.dataset_id,
            streaming=True,
            cache_dir=cache_dir,
        )
    else:
        raise ValueError(
            f"unsupported data source '{args.data_source}'. "
            "Only 'tinystories' is implemented right now."
        )

    log_message(
        f"Packing {len(train_texts)} training documents and {len(val_texts)} validation documents "
        f"with the {args.tokenizer} tokenizer"
    )
    train_tokens = pack_documents(train_texts, tokenizer, add_bos=True)
    val_tokens = pack_documents(val_texts, tokenizer, add_bos=True)
    train_dataset = PackedTokenDataset(train_tokens, args.seq_len)
    val_dataset = PackedTokenDataset(val_tokens, args.seq_len)
    log_message(
        f"Prepared token datasets: train_sequences={len(train_dataset)}, val_sequences={len(val_dataset)}"
    )
    return (train_dataset, val_dataset, val_texts[:3])


def compute_lm_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
    )


def resolve_amp_dtype(device: torch.device, amp_mode: str) -> torch.dtype | None:
    if device.type != "cuda" or amp_mode == "off":
        return None

    supports_bf16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    if amp_mode == "auto":
        amp_mode = "bf16" if supports_bf16 else "fp16"

    if amp_mode == "bf16":
        if not supports_bf16:
            raise ValueError("--amp bf16 requested but this GPU does not report bfloat16 support")
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16
    raise ValueError(f"unsupported amp mode: {amp_mode}")


def autocast_context(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def configure_cuda_backend(device: torch.device, allow_tf32: bool) -> None:
    if device.type != "cuda":
        return

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    if allow_tf32:
        torch.set_float32_matmul_precision("high")


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader[torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    non_blocking: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=non_blocking)
        with autocast_context(device, amp_dtype):
            logits = model(batch)
            loss = compute_lm_loss(logits, batch)
        total_loss += loss.item()
        total_batches += 1
    return total_loss / max(total_batches, 1)


@torch.no_grad()
def sample_generations(
    model: TinyMambaLM,
    tokenizer: ByteTokenizer,
    device: torch.device,
    max_new_tokens: int,
    amp_dtype: torch.dtype | None,
) -> list[tuple[str, str]]:
    prompts = [
        "Once upon a time",
        "Lily saw a small dragon",
        "Tom and his sister",
    ]
    samples: list[tuple[str, str]] = []
    model.eval()
    for prompt in prompts:
        prompt_ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long, device=device)
        with autocast_context(device, amp_dtype):
            generated = model.generate(prompt_ids, eos_id=tokenizer.eos_id, max_new_tokens=max_new_tokens)
        text = tokenizer.decode(generated[0].tolist())
        samples.append((prompt, text))
    return samples


def save_checkpoint(
    path: Path,
    model: TinyMambaLM,
    tokenizer: ByteTokenizer,
    args: argparse.Namespace,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "model_config": model.config.to_dict(),
        "tokenizer": tokenizer.to_state(),
        "train_args": vars(args),
    }
    torch.save(payload, path)


def main() -> None:
    args = build_arg_parser().parse_args()
    set_seed(args.seed)

    if args.architecture == "mamba2" and args.mimo_rank != 1:
        raise ValueError("mimo-rank is only used by the mamba3 architecture; set --mimo-rank 1 for mamba2")

    device = torch.device(args.device)
    configure_cuda_backend(device, allow_tf32=args.tf32)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_message(
        f"Starting pretraining: device={device}, architecture={args.architecture}, "
        f"output_dir={output_dir}, tokenizer={args.tokenizer}"
    )
    if device.type == "cuda":
        log_message("Dataset preparation runs on CPU before the first CUDA step.")

    resolved_num_workers = args.num_workers if args.num_workers >= 0 else (2 if device.type == "cuda" else 0)
    if resolved_num_workers < 0:
        raise ValueError("num-workers must be >= 0")
    if resolved_num_workers > 0 and args.prefetch_factor < 1:
        raise ValueError("prefetch-factor must be at least 1 when num-workers > 0")

    pin_memory = args.pin_memory if args.pin_memory is not None else device.type == "cuda"
    non_blocking = bool(pin_memory and device.type == "cuda")
    amp_dtype = resolve_amp_dtype(device, args.amp)
    amp_label = "off"
    if amp_dtype == torch.float16:
        amp_label = "fp16"
    elif amp_dtype == torch.bfloat16:
        amp_label = "bf16"

    tokenizer = build_tokenizer(args.tokenizer)
    if not isinstance(tokenizer, ByteTokenizer):
        raise ValueError("TinyStories pretraining is configured for the byte tokenizer")

    train_dataset, val_dataset, preview_texts = build_datasets(args, tokenizer)
    log_message("Initializing model and moving it to the target device")
    config = MambaConfig(
        vocab_size=tokenizer.vocab_size,
        architecture=args.architecture,
        d_model=args.d_model,
        n_layers=args.n_layers,
        expand=args.expand,
        head_dim=args.head_dim,
        state_dim=args.state_dim,
        conv_kernel=args.conv_kernel,
        mimo_rank=args.mimo_rank,
        bc_norm_eps=args.bc_norm_eps,
        dropout=args.dropout,
    )
    model = TinyMambaLM(config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    run_model: torch.nn.Module = model
    if args.compile:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this torch build")
        log_message(
            "torch.compile enabled. This model runs an explicit per-token Python scan inside each block, "
            "so the first compiled forward can take a long time before any step log appears."
        )
        run_model = torch.compile(model)

    loader_kwargs: dict[str, int | bool] = {
        "batch_size": args.batch_size,
        "num_workers": resolved_num_workers,
        "pin_memory": pin_memory,
    }
    if resolved_num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    best_val_loss = float("inf")
    run_start = time.perf_counter()

    with (output_dir / "dataset_preview.json").open("w", encoding="utf-8") as handle:
        json.dump({"preview_texts": preview_texts}, handle, indent=2)

    print_section(
        "PRETRAIN RUN",
        make_run_rows(
            device=device,
            output_dir=str(output_dir),
            parameter_count=parameter_count,
            train_examples=len(train_dataset),
            val_examples=len(val_dataset),
            train_batches=len(train_loader),
            val_batches=len(val_loader),
            extra_rows=[
                ("epochs", str(args.epochs)),
                ("batch_size", str(args.batch_size)),
                ("seq_len", str(args.seq_len)),
                ("log_every", str(args.log_every)),
                ("amp", amp_label),
                ("compile", str(args.compile)),
                ("num_workers", str(resolved_num_workers)),
                ("pin_memory", str(pin_memory)),
                ("tf32", str(args.tf32 and device.type == "cuda")),
            ],
        ),
    )

    for epoch in range(1, args.epochs + 1):
        run_model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        running_loss: torch.Tensor | float
        if device.type == "cuda":
            running_loss = torch.zeros((), device=device)
        else:
            running_loss = 0.0
        epoch_start = time.perf_counter()
        progress = EpochProgress(
            run_name="pretrain",
            epoch=epoch,
            total_epochs=args.epochs,
            steps_per_epoch=len(train_loader),
            total_steps=args.epochs * len(train_loader),
            start_time=run_start,
            epoch_start_time=epoch_start,
        )
        log_message(f"Epoch {epoch}: waiting for the first training batch")
        for step, batch in enumerate(train_loader, start=1):
            step_start = time.perf_counter()
            if step == 1:
                log_message(f"Epoch {epoch} step 1: first batch loaded, moving batch to {device}")
            batch = batch.to(device, non_blocking=non_blocking)
            optimizer.zero_grad(set_to_none=True)
            if step == 1:
                if args.compile:
                    log_message(
                        "Epoch 1 step 1: entering first compiled forward pass. "
                        "If this line is the last one you see, rerun without --compile."
                    )
                else:
                    log_message(f"Epoch {epoch} step 1: entering first forward pass")
            with autocast_context(device, amp_dtype):
                logits = run_model(batch)
                loss = compute_lm_loss(logits, batch)
            if step == 1:
                log_message(f"Epoch {epoch} step 1: forward pass finished, starting backward")

            if grad_scaler.is_enabled():
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            if step == 1:
                log_message(f"Epoch {epoch} step 1: optimizer step finished")

            if isinstance(running_loss, torch.Tensor):
                running_loss = running_loss + loss.detach()
            else:
                running_loss += loss.item()
            progress.update(
                batch_examples=batch.size(0),
                batch_tokens=batch.numel(),
                batch_time=time.perf_counter() - step_start,
            )
            if progress.should_log(step=step, log_every=args.log_every):
                average_loss = running_loss / max(step, 1)
                average_loss_value = average_loss.item() if isinstance(average_loss, torch.Tensor) else average_loss
                progress.log_step(
                    step=step,
                    lr=optimizer.param_groups[0]["lr"],
                    average_loss=average_loss_value,
                )

        train_loss = running_loss / max(len(train_loader), 1)
        train_loss_value = train_loss.item() if isinstance(train_loss, torch.Tensor) else train_loss

        val_loss = evaluate_loss(
            run_model,
            val_loader,
            device,
            amp_dtype=amp_dtype,
            non_blocking=non_blocking,
        )
        perplexity = math.exp(min(val_loss, 20.0))
        save_checkpoint(output_dir / "last.pt", model, tokenizer, args)
        checkpoint_status = "updated last.pt"
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(output_dir / "best.pt", model, tokenizer, args)
            checkpoint_status = "updated last.pt and best.pt"

        print_section(
            "PRETRAIN EPOCH SUMMARY",
            summarize_epoch_rows(
                epoch=epoch,
                total_epochs=args.epochs,
                train_loss=train_loss_value,
                primary_metric_name="val_loss",
                primary_metric_value=val_loss,
                best_metric_name="best_val_loss",
                best_metric_value=best_val_loss,
                start_time=run_start,
                epoch_start_time=epoch_start,
                completed_steps=epoch * len(train_loader),
                total_steps=args.epochs * len(train_loader),
                examples_seen=progress.examples_seen,
                tokens_seen=progress.tokens_seen,
                cuda_device=device if device.type == "cuda" else None,
                checkpoint_status=checkpoint_status,
                extra_rows=[("val_ppl", f"{perplexity:.2f}")],
            ),
        )
        print_samples(
            "PRETRAIN SAMPLES",
            [
                [("prompt", prompt), ("sample", text)]
                for prompt, text in sample_generations(
                    model,
                    tokenizer,
                    device,
                    args.max_new_tokens,
                    amp_dtype=amp_dtype,
                )
            ],
        )


if __name__ == "__main__":
    main()
