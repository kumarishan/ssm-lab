"""Training script for the toy SPO extraction language model."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..common.data import Example, build_splits, parse_output
from ..common.progress import EpochProgress, make_run_rows, print_samples, print_section, summarize_epoch_rows
from ..common.tokenizer import ByteTokenizer, CharTokenizer, build_tokenizer, load_tokenizer_from_state
from .model import MambaConfig, TinyMambaLM, load_state_dict_compat


TokenizerLike = CharTokenizer | ByteTokenizer


class PromptDataset(Dataset[tuple[list[int], int, Example]]):
    """Store concatenated prompt+target sequences and where the target begins."""

    def __init__(self, examples: list[Example], tokenizer: TokenizerLike) -> None:
        self.items: list[tuple[list[int], int, Example]] = []
        for example in examples:
            prompt_ids = tokenizer.encode(example.prompt)
            target_ids = tokenizer.encode(example.target, add_eos=True)
            # The model sees prompt and answer as one sequence, but we keep the
            # prompt length so the loss can ignore those conditioning tokens.
            self.items.append((prompt_ids + target_ids, len(prompt_ids), example))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[list[int], int, Example]:
        return self.items[index]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible runs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a tiny Mamba-style SPO extractor.")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=256)
    parser.add_argument("--test-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--init-checkpoint", type=str, default="")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="runs/spo_mamba3")
    parser.add_argument("--architecture", choices=["mamba2", "mamba3"], default="mamba3")
    parser.add_argument("--tokenizer", choices=["char", "byte"], default="char")
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--n-layers", type=int, default=5)
    parser.add_argument("--expand", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--state-dim", type=int, default=16)
    parser.add_argument("--conv-kernel", type=int, default=4)
    parser.add_argument("--mimo-rank", type=int, default=2)
    parser.add_argument("--bc-norm-eps", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--log-every", type=int, default=25)
    return parser


def collate_batch(
    batch: list[tuple[list[int], int, Example]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, list[Example]]:
    """Pad variable-length sequences while keeping prompt boundaries per example."""

    batch_size = len(batch)
    max_len = max(len(sequence) for sequence, _, _ in batch)
    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    prompt_lengths = torch.zeros(batch_size, dtype=torch.long)
    examples: list[Example] = []

    for index, (sequence, prompt_length, example) in enumerate(batch):
        input_ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        prompt_lengths[index] = prompt_length
        examples.append(example)

    return input_ids, prompt_lengths, examples


def compute_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    prompt_lengths: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """Teacher-force the whole sequence but score only the answer tokens."""

    # In causal LM training, position t predicts token t + 1:
    #
    #   p_theta(x_{t+1} | x_0, ..., x_t)
    #
    # So we drop the last logit and the first label to align predictions with
    # their next-token targets.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].clone()
    shift_labels[shift_labels == pad_id] = -100

    for row, prompt_length in enumerate(prompt_lengths.tolist()):
        # The prompt is conditioning context, not something we ask the model to learn
        # to reproduce. Only the generated answer portion contributes to the loss.
        ignore_upto = max(prompt_length - 1, 0)
        shift_labels[row, :ignore_upto] = -100

    # Cross-entropy here is:
    #
    #   L = -(1 / N) * sum_i log softmax(logits_i)[target_i]
    #
    # where N counts only unmasked positions. PyTorch ignores entries whose label
    # is -100, so prompt tokens and padding do not affect the loss.
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def greedy_decode(
    model: TinyMambaLM,
    tokenizer: TokenizerLike,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
) -> str:
    """Generate one deterministic prediction for a prompt."""

    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(prompt_ids, eos_id=tokenizer.eos_id, max_new_tokens=max_new_tokens)
    new_tokens = generated[0, prompt_ids.size(1) :].tolist()
    return tokenizer.decode(new_tokens)


@torch.no_grad()
def evaluate_loss(
    model: TinyMambaLM,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, list[Example]]],
    pad_id: int,
    device: torch.device,
) -> float:
    """Average token loss over an evaluation loader."""

    model.eval()
    total_loss = 0.0
    total_batches = 0

    for input_ids, prompt_lengths, _ in loader:
        input_ids = input_ids.to(device)
        prompt_lengths = prompt_lengths.to(device)
        logits = model(input_ids)
        loss = compute_loss(logits, input_ids, prompt_lengths, pad_id)
        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def evaluate_exact_match(
    model: TinyMambaLM,
    tokenizer: TokenizerLike,
    examples: list[Example],
    device: torch.device,
    sample_count: int,
    max_new_tokens: int,
) -> tuple[float, list[tuple[str, str, str]]]:
    """Measure whether the decoded triple list matches the target exactly."""

    model.eval()
    subset = examples[:sample_count]
    matches = 0
    samples: list[tuple[str, str, str]] = []

    for example in subset:
        prediction = greedy_decode(model, tokenizer, example.prompt, device, max_new_tokens)
        if parse_output(prediction) == example.triples:
            matches += 1
        if len(samples) < 3:
            samples.append((example.sentence, example.target, prediction))

    accuracy = matches / max(len(subset), 1)
    return accuracy, samples


def save_checkpoint(
    path: Path,
    model: TinyMambaLM,
    tokenizer: TokenizerLike,
    args: argparse.Namespace,
) -> None:
    """Save weights plus enough metadata to restore training or run inference."""

    payload = {
        "model_state": model.state_dict(),
        "model_config": model.config.to_dict(),
        "tokenizer": tokenizer.to_state(),
        "train_args": vars(args),
    }
    torch.save(payload, path)


def maybe_load_init_checkpoint(
    model: TinyMambaLM,
    tokenizer: TokenizerLike,
    checkpoint_path: str,
    device: torch.device,
) -> None:
    """Initialize from a previous checkpoint when tokenizer and shape match."""

    if not checkpoint_path:
        return

    payload = torch.load(checkpoint_path, map_location=device)
    checkpoint_tokenizer = load_tokenizer_from_state(payload["tokenizer"])
    if checkpoint_tokenizer.to_state() != tokenizer.to_state():
        raise ValueError("init checkpoint tokenizer does not match the selected tokenizer")

    load_state_dict_compat(model, payload["model_state"])


def main() -> None:
    args = build_arg_parser().parse_args()
    set_seed(args.seed)

    if args.architecture == "mamba2" and args.mimo_rank != 1:
        raise ValueError("mimo-rank is only used by the mamba3 architecture; set --mimo-rank 1 for mamba2")

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = build_tokenizer(args.tokenizer)
    train_examples, val_examples, test_examples = build_splits(
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )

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
    maybe_load_init_checkpoint(model, tokenizer, args.init_checkpoint, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    train_dataset = PromptDataset(train_examples, tokenizer)
    val_dataset = PromptDataset(val_examples, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_id),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val_loss = float("inf")
    run_start = time.perf_counter()

    # Save a small slice of the synthetic data so it is easy to inspect what the
    # model is being trained to copy and format.
    with (output_dir / "examples.json").open("w", encoding="utf-8") as handle:
        json.dump(
            [
                {
                    "sentence": example.sentence,
                    "target": example.target,
                    "triples": example.triples,
                }
                for example in train_examples[:20]
            ],
            handle,
            indent=2,
        )

    print_section(
        "SPO TRAIN RUN",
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
                ("eval_samples", str(args.eval_samples)),
                ("log_every", str(args.log_every)),
            ],
        ),
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        running_loss: torch.Tensor | float
        if device.type == "cuda":
            running_loss = torch.zeros((), device=device)
        else:
            running_loss = 0.0
        epoch_start = time.perf_counter()
        progress = EpochProgress(
            run_name="train",
            epoch=epoch,
            total_epochs=args.epochs,
            steps_per_epoch=len(train_loader),
            total_steps=args.epochs * len(train_loader),
            start_time=run_start,
            epoch_start_time=epoch_start,
        )

        for step, (input_ids, prompt_lengths, _) in enumerate(train_loader, start=1):
            step_start = time.perf_counter()
            input_ids = input_ids.to(device)
            prompt_lengths = prompt_lengths.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = compute_loss(logits, input_ids, prompt_lengths, tokenizer.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            if isinstance(running_loss, torch.Tensor):
                running_loss = running_loss + loss.detach()
            else:
                running_loss += loss.item()
            progress.update(
                batch_examples=input_ids.size(0),
                batch_tokens=input_ids.numel(),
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

        val_loss = evaluate_loss(model, val_loader, tokenizer.pad_id, device)
        exact_match, sample_predictions = evaluate_exact_match(
            model,
            tokenizer,
            val_examples,
            device,
            sample_count=args.eval_samples,
            max_new_tokens=args.max_new_tokens,
        )

        # Keep both the latest state and the best validation checkpoint.
        save_checkpoint(output_dir / "last.pt", model, tokenizer, args)
        checkpoint_status = "updated last.pt"
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(output_dir / "best.pt", model, tokenizer, args)
            checkpoint_status = "updated last.pt and best.pt"

        print_section(
            "SPO EPOCH SUMMARY",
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
                extra_rows=[("val_exact_match", f"{exact_match:.3f}")],
            ),
        )
        print_samples(
            "SPO VALIDATION SAMPLES",
            [
                [("sentence", sentence), ("target", target), ("pred", prediction)]
                for sentence, target, prediction in sample_predictions
            ],
        )

    # Reload the best checkpoint before reporting test accuracy.
    checkpoint = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    test_accuracy, test_samples = evaluate_exact_match(
        model,
        tokenizer,
        test_examples,
        device,
        sample_count=min(args.test_size, 128),
        max_new_tokens=args.max_new_tokens,
    )
    print_section(
        "SPO TEST SUMMARY",
        [
            ("test_exact_match", f"{test_accuracy:.3f}"),
            ("best_checkpoint", str(output_dir / "best.pt")),
            ("total_elapsed", time.strftime("%H:%M:%S", time.gmtime(time.perf_counter() - run_start))),
        ],
    )
    print_samples(
        "SPO TEST SAMPLES",
        [
            [("sentence", sentence), ("target", target), ("pred", prediction)]
            for sentence, target, prediction in test_samples
        ],
    )

    if test_samples:
        parsed = parse_output(test_samples[0][2])
        print_section("SPO FIRST PARSE", [("parsed_first_prediction", str(parsed))])


if __name__ == "__main__":
    main()
