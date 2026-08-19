"""A deterministic, educational byte-level BPE tokenizer."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from heapq import heapify, heappop, heappush
from typing import Any

from tinyllm.tokenizer.base import (
    Tokenizer,
    normalize_documents,
    ordered_special_tokens,
)

Pair = tuple[int, int]
Merge = tuple[int, int, int]


class ByteBPETokenizer(Tokenizer):
    """Learn byte-pair merges while preserving every UTF-8 input exactly."""

    DEFAULT_SPECIAL_TOKENS = {"bos": "<bos>", "eos": "<eos>"}

    def __init__(
        self,
        *,
        target_vocab_size: int = 4096,
        min_frequency: int = 2,
        pretokenization: str = "whitespace",
        special_tokens: dict[str, str] | None = None,
    ) -> None:
        self.special_tokens = ordered_special_tokens(
            special_tokens, self.DEFAULT_SPECIAL_TOKENS
        )
        self.target_vocab_size = int(target_vocab_size)
        self.min_frequency = int(min_frequency)
        self.pretokenization = pretokenization
        minimum_vocab = 256 + len(self.special_tokens)
        if self.target_vocab_size < minimum_vocab:
            raise ValueError(f"Byte BPE vocab_size must be at least {minimum_vocab}")
        if self.min_frequency <= 0:
            raise ValueError("Byte BPE min_frequency must be positive")
        if self.pretokenization not in {"none", "whitespace"}:
            raise ValueError("pretokenization must be 'none' or 'whitespace'")
        self.merges: list[Merge] = []
        self._merge_ranks: dict[Pair, tuple[int, int]] = {}
        self._id_to_bytes: dict[int, bytes] = {
            index: bytes([index]) for index in range(256)
        }
        self._trained = False

    def train(self, corpus: str | Iterable[str]) -> None:
        documents = normalize_documents(corpus)
        sequence_counts: Counter[tuple[int, ...]] = Counter()
        for document in documents:
            for chunk in self._chunks(document):
                encoded = tuple(chunk.encode("utf-8"))
                if encoded:
                    sequence_counts[encoded] += 1
        if not sequence_counts:
            raise ValueError("Byte BPE training corpus has no UTF-8 bytes")

        self.merges = []
        self._id_to_bytes = {index: bytes([index]) for index in range(256)}
        next_id = 256 + len(self.special_tokens)
        merge_budget = self.target_vocab_size - next_id

        # Track which unique pre-tokenized chunks contain each pair. A merge only
        # changes those chunks, so subsequent counts can be updated incrementally
        # instead of scanning the entire corpus for every vocabulary entry.
        sequences = list(sequence_counts)
        frequencies = [sequence_counts[sequence] for sequence in sequences]
        pair_counts: Counter[Pair] = Counter()
        pair_to_sequences: dict[Pair, set[int]] = defaultdict(set)
        for sequence_id, (sequence, frequency) in enumerate(
            zip(sequences, frequencies, strict=True)
        ):
            local_counts = self._count_pairs(sequence)
            for pair, count in local_counts.items():
                pair_counts[pair] += count * frequency
                pair_to_sequences[pair].add(sequence_id)

        # Negative counts make heapq a max heap. Pair IDs are the remaining tuple
        # fields, which gives deterministic lexicographic tie-breaking.
        pair_heap = [(-count, pair[0], pair[1]) for pair, count in pair_counts.items()]
        heapify(pair_heap)

        for _ in range(merge_budget):
            best_pair: Pair | None = None
            best_frequency = 0
            while pair_heap:
                negative_count, left, right = heappop(pair_heap)
                candidate = (left, right)
                current_count = pair_counts.get(candidate, 0)
                if current_count == -negative_count:
                    best_pair = candidate
                    best_frequency = current_count
                    break
            if best_pair is None or best_frequency < self.min_frequency:
                break

            changed_pairs: set[Pair] = set()
            affected_sequences = sorted(pair_to_sequences.get(best_pair, set()))
            for sequence_id in affected_sequences:
                old_sequence = sequences[sequence_id]
                old_counts = self._count_pairs(old_sequence)
                new_sequence = self._merge_pair(old_sequence, best_pair, next_id)
                new_counts = self._count_pairs(new_sequence)
                sequences[sequence_id] = new_sequence
                frequency = frequencies[sequence_id]

                for pair in old_counts.keys() | new_counts.keys():
                    delta = (new_counts[pair] - old_counts[pair]) * frequency
                    if delta:
                        pair_counts[pair] += delta
                        changed_pairs.add(pair)
                    if new_counts[pair]:
                        pair_to_sequences[pair].add(sequence_id)
                    else:
                        pair_to_sequences[pair].discard(sequence_id)
                        if not pair_to_sequences[pair]:
                            pair_to_sequences.pop(pair, None)

            for pair in changed_pairs:
                count = pair_counts[pair]
                if count <= 0:
                    pair_counts.pop(pair, None)
                    continue
                heappush(pair_heap, (-count, pair[0], pair[1]))

            left, right = best_pair
            self.merges.append((left, right, next_id))
            self._id_to_bytes[next_id] = (
                self._id_to_bytes[left] + self._id_to_bytes[right]
            )
            next_id += 1

        self._rebuild_merge_ranks()
        self._trained = True

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        self._require_trained()
        ids: list[int] = []
        for chunk in self._chunks(text):
            ids.extend(self._encode_bytes(chunk.encode("utf-8")))
        if add_bos:
            if self.bos_id is None:
                raise ValueError("Tokenizer does not define a BOS token")
            ids.insert(0, self.bos_id)
        if add_eos:
            if self.eos_id is None:
                raise ValueError("Tokenizer does not define an EOS token")
            ids.append(self.eos_id)
        return ids

    def decode(
        self,
        ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "strict",
    ) -> str:
        self._require_trained()
        special_by_id = {
            token_id: self.special_tokens[name]
            for name, token_id in self.special_token_ids.items()
        }
        output = bytearray()
        for token_id in ids:
            if token_id in special_by_id:
                if not skip_special_tokens:
                    output.extend(special_by_id[token_id].encode("utf-8"))
                continue
            piece = self._id_to_bytes.get(token_id)
            if piece is None:
                raise ValueError(f"Token ID out of range: {token_id}")
            output.extend(piece)
        return bytes(output).decode("utf-8", errors=errors)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.special_tokens) + len(self.merges)

    @property
    def special_token_ids(self) -> dict[str, int]:
        return {name: 256 + index for index, name in enumerate(self.special_tokens)}

    def to_dict(self) -> dict[str, Any]:
        self._require_trained()
        return {
            "format_version": self.format_version,
            "type": "byte_bpe",
            "target_vocab_size": self.target_vocab_size,
            "min_frequency": self.min_frequency,
            "pretokenization": self.pretokenization,
            "special_tokens": self.special_tokens,
            "merges": [list(merge) for merge in self.merges],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ByteBPETokenizer:
        if payload.get("format_version") != cls.format_version:
            raise ValueError("Unsupported Byte BPE tokenizer format version")
        special_tokens = payload.get("special_tokens")
        merges = payload.get("merges")
        if not isinstance(special_tokens, dict) or not isinstance(merges, list):
            raise ValueError("Invalid Byte BPE tokenizer state")
        tokenizer = cls(
            target_vocab_size=int(payload["target_vocab_size"]),
            min_frequency=int(payload["min_frequency"]),
            pretokenization=str(payload["pretokenization"]),
            special_tokens={
                str(name): str(token) for name, token in special_tokens.items()
            },
        )
        next_id = 256 + len(tokenizer.special_tokens)
        for raw_merge in merges:
            if not (
                isinstance(raw_merge, list)
                and len(raw_merge) == 3
                and all(isinstance(value, int) for value in raw_merge)
            ):
                raise ValueError("Each Byte BPE merge must contain three integers")
            left, right, new_id = raw_merge
            if new_id != next_id:
                raise ValueError("Byte BPE merge IDs are not sequential")
            if (
                left not in tokenizer._id_to_bytes
                or right not in tokenizer._id_to_bytes
            ):
                raise ValueError("Byte BPE merge references an unknown token ID")
            tokenizer.merges.append((left, right, new_id))
            tokenizer._id_to_bytes[new_id] = (
                tokenizer._id_to_bytes[left] + tokenizer._id_to_bytes[right]
            )
            next_id += 1
        tokenizer._rebuild_merge_ranks()
        tokenizer._trained = True
        return tokenizer

    def _chunks(self, text: str) -> list[str]:
        if self.pretokenization == "none":
            return [text] if text else []
        return re.findall(r"\s+|[^\s]+", text, flags=re.UNICODE)

    @staticmethod
    def _count_pairs(sequence: tuple[int, ...]) -> Counter[Pair]:
        return Counter(zip(sequence, sequence[1:], strict=False))

    def _encode_bytes(self, data: bytes) -> list[int]:
        sequence = list(data)
        while len(sequence) >= 2:
            candidates = {
                pair: self._merge_ranks[pair]
                for pair in zip(sequence, sequence[1:], strict=False)
                if pair in self._merge_ranks
            }
            if not candidates:
                break
            best_pair = min(candidates, key=lambda pair: candidates[pair][0])
            new_id = candidates[best_pair][1]
            sequence = list(self._merge_pair(tuple(sequence), best_pair, new_id))
        return sequence

    @staticmethod
    def _merge_pair(
        sequence: tuple[int, ...], pair: Pair, new_id: int
    ) -> tuple[int, ...]:
        merged: list[int] = []
        index = 0
        while index < len(sequence):
            if (
                index + 1 < len(sequence)
                and sequence[index] == pair[0]
                and sequence[index + 1] == pair[1]
            ):
                merged.append(new_id)
                index += 2
            else:
                merged.append(sequence[index])
                index += 1
        return tuple(merged)

    def _rebuild_merge_ranks(self) -> None:
        self._merge_ranks = {
            (left, right): (rank, new_id)
            for rank, (left, right, new_id) in enumerate(self.merges)
        }

    def _require_trained(self) -> None:
        if not self._trained:
            raise RuntimeError("Byte BPE tokenizer must be trained before use")
