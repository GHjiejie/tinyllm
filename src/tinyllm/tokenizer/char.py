"""Deterministic Unicode character tokenizer."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from tinyllm.tokenizer.base import (
    Tokenizer,
    normalize_documents,
    ordered_special_tokens,
)


class CharTokenizer(Tokenizer):
    """Map each Unicode code point in the training corpus to one token."""

    DEFAULT_SPECIAL_TOKENS = {
        "bos": "<bos>",
        "eos": "<eos>",
        "unk": "<unk>",
    }

    def __init__(self, special_tokens: dict[str, str] | None = None) -> None:
        self.special_tokens = ordered_special_tokens(
            special_tokens, self.DEFAULT_SPECIAL_TOKENS
        )
        if any(len(token) == 1 for token in self.special_tokens.values()):
            raise ValueError(
                "Character tokenizer special tokens must contain multiple characters"
            )
        self._tokens: list[str] = list(self.special_tokens.values())
        self._token_to_id: dict[str, int] = {
            token: index for index, token in enumerate(self._tokens)
        }
        self._trained = False

    def train(self, corpus: str | Iterable[str]) -> None:
        documents = normalize_documents(corpus)
        characters = sorted(
            {character for document in documents for character in document}
        )
        special_values = set(self.special_tokens.values())
        self._tokens = list(self.special_tokens.values()) + [
            character for character in characters if character not in special_values
        ]
        self._token_to_id = {token: index for index, token in enumerate(self._tokens)}
        self._trained = True

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        self._require_trained()
        unk_id = self.unk_id
        if unk_id is None:
            unknown = sorted(set(text) - set(self._token_to_id))
            if unknown:
                raise ValueError(f"Text contains unknown characters: {unknown!r}")
        ids = [self._token_to_id.get(character, unk_id) for character in text]
        if any(token_id is None for token_id in ids):
            raise RuntimeError("Unknown token handling failed")
        encoded = [int(token_id) for token_id in ids]
        if add_bos:
            if self.bos_id is None:
                raise ValueError("Tokenizer does not define a BOS token")
            encoded.insert(0, self.bos_id)
        if add_eos:
            if self.eos_id is None:
                raise ValueError("Tokenizer does not define an EOS token")
            encoded.append(self.eos_id)
        return encoded

    def decode(
        self,
        ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "strict",
    ) -> str:
        self._require_trained()
        if errors not in {"strict", "replace", "ignore"}:
            raise ValueError("errors must be strict, replace, or ignore")
        special_ids = set(self.special_token_ids.values())
        pieces: list[str] = []
        for token_id in ids:
            if token_id < 0 or token_id >= len(self._tokens):
                raise ValueError(f"Token ID out of range: {token_id}")
            if skip_special_tokens and token_id in special_ids:
                continue
            pieces.append(self._tokens[token_id])
        return "".join(pieces)

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @property
    def special_token_ids(self) -> dict[str, int]:
        return {
            name: self._token_to_id[token]
            for name, token in self.special_tokens.items()
        }

    def to_dict(self) -> dict[str, Any]:
        self._require_trained()
        return {
            "format_version": self.format_version,
            "type": "char",
            "special_tokens": self.special_tokens,
            "tokens": self._tokens,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CharTokenizer:
        if payload.get("format_version") != cls.format_version:
            raise ValueError("Unsupported character tokenizer format version")
        tokens = payload.get("tokens")
        special_tokens = payload.get("special_tokens")
        if not isinstance(tokens, list) or not all(
            isinstance(token, str) for token in tokens
        ):
            raise ValueError("Character tokenizer tokens must be a list of strings")
        if not isinstance(special_tokens, dict):
            raise ValueError("Character tokenizer special_tokens must be a mapping")
        tokenizer = cls(
            {str(name): str(token) for name, token in special_tokens.items()}
        )
        if len(tokens) != len(set(tokens)):
            raise ValueError("Character tokenizer contains duplicate tokens")
        expected_specials = list(tokenizer.special_tokens.values())
        if tokens[: len(expected_specials)] != expected_specials:
            raise ValueError("Character tokenizer special token IDs are inconsistent")
        tokenizer._tokens = list(tokens)
        tokenizer._token_to_id = {
            token: index for index, token in enumerate(tokenizer._tokens)
        }
        tokenizer._trained = True
        return tokenizer

    def _require_trained(self) -> None:
        if not self._trained:
            raise RuntimeError("Character tokenizer must be trained before use")
