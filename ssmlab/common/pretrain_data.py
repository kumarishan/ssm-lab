"""Raw-text data utilities for language-model pretraining."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer, CharTokenizer


TokenizerLike = CharTokenizer | ByteTokenizer


def read_local_texts(path: str | Path) -> list[str]:
    """Load a local text corpus, preferring blank-line separated documents."""

    text = Path(path).read_text(encoding="utf-8")
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    if blocks:
        return blocks
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines or [text]


def load_tinystories_texts(
    split: str,
    max_examples: int,
    dataset_id: str = "roneneldan/TinyStories",
    streaming: bool = True,
    cache_dir: str | None = None,
) -> list[str]:
    """Load a bounded TinyStories subset from the official Hugging Face dataset."""

    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on optional runtime package
        raise RuntimeError(
            "TinyStories loading requires the 'datasets' package. Run `uv sync` first."
        ) from exc

    if max_examples < 1:
        raise ValueError("max_examples must be at least 1")

    dataset = load_dataset(dataset_id, split=split, streaming=streaming, cache_dir=cache_dir)
    texts: list[str] = []
    for example in dataset:
        text = example["text"].strip()
        if not text:
            continue
        texts.append(text)
        if len(texts) >= max_examples:
            break
    return texts


def pack_documents(
    texts: list[str],
    tokenizer: TokenizerLike,
    add_bos: bool = False,
) -> list[int]:
    """Concatenate documents into one token stream with EOS separators."""

    tokens: list[int] = []
    for text in texts:
        if isinstance(tokenizer, ByteTokenizer):
            tokens.extend(tokenizer.encode(text, add_bos=add_bos, add_eos=True))
        else:
            tokens.extend(tokenizer.encode(text, add_eos=True))
    return tokens


class PackedTokenDataset(Dataset[torch.Tensor]):
    """Slice one long token stream into fixed-length autoregressive training windows."""

    def __init__(self, tokens: list[int], seq_len: int) -> None:
        if seq_len < 8:
            raise ValueError("seq_len must be at least 8")
        if len(tokens) <= seq_len:
            raise ValueError("not enough tokens to build even one training sequence")

        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.seq_len = seq_len
        self.count = (len(tokens) - 1) // seq_len

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> torch.Tensor:
        start = index * self.seq_len
        end = start + self.seq_len + 1
        return self.tokens[start:end]
