"""Common tokenizer protocol and persistence dispatch."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any


class Tokenizer(ABC):
    """Minimal interface shared by all TinyLLM tokenizers."""

    format_version = 1

    @abstractmethod
    def train(self, corpus: str | Iterable[str]) -> None:
        """Learn vocabulary state from one string or an iterable of documents."""

    @abstractmethod
    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """Encode text into token IDs."""

    @abstractmethod
    def decode(
        self,
        ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "strict",
    ) -> str:
        """Decode token IDs back into text."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return the total vocabulary size, including special tokens."""

    @property
    @abstractmethod
    def special_token_ids(self) -> dict[str, int]:
        """Map semantic names such as ``bos`` to IDs."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return all state required to reconstruct this tokenizer."""

    @property
    def bos_id(self) -> int | None:
        return self.special_token_ids.get("bos")

    @property
    def eos_id(self) -> int | None:
        return self.special_token_ids.get("eos")

    @property
    def pad_id(self) -> int | None:
        return self.special_token_ids.get("pad")

    @property
    def unk_id(self) -> int | None:
        return self.special_token_ids.get("unk")

    def save(self, path: str | Path) -> None:
        """Persist tokenizer state as deterministic, human-readable JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True
        )
        destination.write_text(serialized + "\n", encoding="utf-8")


def tokenizer_from_dict(payload: dict[str, Any]) -> Tokenizer:
    """Reconstruct a tokenizer from embedded or JSON state."""

    tokenizer_type = payload.get("type")
    if tokenizer_type == "char":
        from tinyllm.tokenizer.char import CharTokenizer

        return CharTokenizer.from_dict(payload)
    if tokenizer_type == "byte_bpe":
        from tinyllm.tokenizer.byte_bpe import ByteBPETokenizer

        return ByteBPETokenizer.from_dict(payload)
    raise ValueError(f"Unsupported tokenizer type: {tokenizer_type!r}")


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load tokenizer JSON and validate its implementation type."""

    tokenizer_path = Path(path)
    try:
        payload = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Tokenizer file must contain a JSON object")
    return tokenizer_from_dict(payload)


def normalize_documents(corpus: str | Iterable[str]) -> list[str]:
    """Normalize corpus input without accidentally iterating a string by char."""

    documents = [corpus] if isinstance(corpus, str) else list(corpus)
    if not documents:
        raise ValueError("Tokenizer training corpus is empty")
    if not all(isinstance(document, str) for document in documents):
        raise TypeError("Tokenizer corpus must contain strings")
    return documents


def ordered_special_tokens(
    supplied: dict[str, str] | None, defaults: dict[str, str]
) -> dict[str, str]:
    """Return special tokens in a stable semantic order."""

    tokens = dict(defaults)
    if supplied:
        tokens.update(supplied)
    priority = {"pad": 0, "bos": 1, "eos": 2, "unk": 3}
    ordered_names = sorted(tokens, key=lambda name: (priority.get(name, 100), name))
    values = [tokens[name] for name in ordered_names]
    if len(values) != len(set(values)):
        raise ValueError("Special token strings must be unique")
    return {name: tokens[name] for name in ordered_names}
