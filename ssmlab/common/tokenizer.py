"""Tokenizers used by the toy language model."""

from __future__ import annotations

from typing import Any

from .data import normalize_text


class CharTokenizer:
    """Map normalized text to character IDs and back again."""

    def __init__(self, alphabet: str | None = None) -> None:
        base_alphabet = alphabet or "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?-()[]'/"
        self.alphabet = base_alphabet
        self.kind = "char"
        # Special symbols occupy the first slots so checkpoints are stable.
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"
        self.id_to_token = [self.pad_token, self.eos_token, self.unk_token, *list(self.alphabet)]
        self.token_to_id = {token: idx for idx, token in enumerate(self.id_to_token)}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.eos_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.unk_token]

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        """Normalize text and convert each character into a token ID."""

        normalized = normalize_text(text)
        ids = [self.token_to_id.get(ch, self.unk_id) for ch in normalized]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> str:
        """Convert token IDs back to text, skipping padding and control symbols."""

        chars: list[str] = []
        for idx in ids:
            if idx == self.eos_id and stop_at_eos:
                break
            if idx == self.pad_id:
                continue
            token = self.id_to_token[idx]
            if token.startswith("<"):
                continue
            chars.append(token)
        return "".join(chars)

    def to_state(self) -> dict[str, Any]:
        """Serialize enough metadata to rebuild the tokenizer."""

        return {"kind": self.kind, "alphabet": self.alphabet}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "CharTokenizer":
        """Rebuild a tokenizer from checkpoint metadata."""

        return cls(alphabet=state.get("alphabet"))


class ByteTokenizer:
    """A simple byte-level tokenizer that preserves raw text exactly."""

    def __init__(self) -> None:
        self.kind = "byte"
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.bos_token = "<bos>"
        self.id_to_token = [self.pad_token, self.eos_token, self.bos_token]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.id_to_token)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def eos_id(self) -> int:
        return 1

    @property
    def bos_id(self) -> int:
        return 2

    def encode(self, text: str, add_eos: bool = False, add_bos: bool = False) -> list[int]:
        """Convert UTF-8 bytes to token IDs."""

        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(byte + len(self.id_to_token) for byte in text.encode("utf-8"))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> str:
        """Convert token IDs back to UTF-8 text, skipping control symbols."""

        buffer = bytearray()
        for idx in ids:
            if idx == self.eos_id and stop_at_eos:
                break
            if idx < len(self.id_to_token):
                continue
            buffer.append(idx - len(self.id_to_token))
        return buffer.decode("utf-8", errors="replace")

    def to_state(self) -> dict[str, Any]:
        """Byte tokenization has fixed metadata, so only the kind is needed."""

        return {"kind": self.kind}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "ByteTokenizer":
        """Rebuild the tokenizer from checkpoint metadata."""

        _ = state
        return cls()


def build_tokenizer(name: str) -> CharTokenizer | ByteTokenizer:
    """Create a tokenizer from a short CLI-friendly name."""

    if name == "char":
        return CharTokenizer()
    if name == "byte":
        return ByteTokenizer()
    raise ValueError(f"unknown tokenizer: {name}")


def load_tokenizer_from_state(state: dict[str, Any]) -> CharTokenizer | ByteTokenizer:
    """Restore any supported tokenizer from checkpoint metadata."""

    kind = state.get("kind", "char")
    if kind == "char":
        return CharTokenizer.from_state(state)
    if kind == "byte":
        return ByteTokenizer.from_state(state)
    raise ValueError(f"unknown tokenizer kind in checkpoint: {kind}")
