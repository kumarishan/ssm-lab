"""CLI for loading a checkpoint and extracting triples from new text."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..common.data import build_prompt, parse_output
from ..common.tokenizer import ByteTokenizer, CharTokenizer, load_tokenizer_from_state
from .model import MambaConfig, TinyMambaLM, load_state_dict_compat


TokenizerLike = CharTokenizer | ByteTokenizer


def load_model(checkpoint_path: str, device: torch.device) -> tuple[TinyMambaLM, TokenizerLike]:
    """Restore the model and tokenizer exactly as they were saved."""

    payload = torch.load(Path(checkpoint_path), map_location=device)
    tokenizer = load_tokenizer_from_state(payload["tokenizer"])
    config = MambaConfig.from_dict(payload["model_config"])
    model = TinyMambaLM(config).to(device)
    load_state_dict_compat(model, payload["model_state"])
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_text(
    model: TinyMambaLM,
    tokenizer: TokenizerLike,
    text: str,
    device: torch.device,
    max_new_tokens: int,
) -> str:
    """Build the training-style prompt and decode only the newly generated answer."""

    prompt = build_prompt(text)
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(input_ids, eos_id=tokenizer.eos_id, max_new_tokens=max_new_tokens)
    return tokenizer.decode(generated[0, input_ids.size(1) :].tolist())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run inference with the tiny Mamba SPO extractor.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--text", type=str, default="")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    device = torch.device(args.device)
    model, tokenizer = load_model(args.checkpoint, device)

    # Support both one-shot CLI usage and an interactive REPL.
    if args.text:
        prediction = generate_text(model, tokenizer, args.text, device, args.max_new_tokens)
        print(f"raw: {prediction}")
        print(f"triples: {parse_output(prediction)}")
        return

    while True:
        try:
            text = input("sentence> ").strip()
        except EOFError:
            break
        if not text:
            continue
        prediction = generate_text(model, tokenizer, text, device, args.max_new_tokens)
        print(f"raw: {prediction}")
        print(f"triples: {parse_output(prediction)}")


if __name__ == "__main__":
    main()
