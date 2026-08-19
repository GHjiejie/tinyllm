"""UTF-8 corpus loading, leakage-safe splitting, encoding, and batching."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import torch

from tinyllm.config import DataConfig
from tinyllm.tokenizer.base import Tokenizer


def read_documents(paths: Sequence[str], *, encoding: str = "utf-8") -> list[str]:
    """Read each configured path as one document."""

    documents: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            document = path.read_text(encoding=encoding)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Corpus file not found: {path}") from exc
        if document:
            documents.append(document)
    if not documents:
        raise ValueError("Corpus contains no non-empty documents")
    return documents


def split_documents(
    documents: Sequence[str], validation_fraction: float
) -> tuple[list[str], list[str]]:
    """Split raw documents before token windows are created."""

    if not documents:
        raise ValueError("Cannot split an empty document collection")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(documents) > 1:
        validation_count = max(1, round(len(documents) * validation_fraction))
        validation_count = min(validation_count, len(documents) - 1)
        return list(documents[:-validation_count]), list(documents[-validation_count:])

    document = documents[0]
    if len(document) < 2:
        raise ValueError("A single-document corpus needs at least two characters")
    split_at = int(len(document) * (1.0 - validation_fraction))
    split_at = min(max(split_at, 1), len(document) - 1)
    return [document[:split_at]], [document[split_at:]]


def load_train_validation_documents(
    config: DataConfig,
) -> tuple[list[str], list[str]]:
    """Load an explicit validation set or create a raw-text split."""

    training_documents = read_documents(config.train_files, encoding=config.encoding)
    if config.validation_files:
        validation_documents = read_documents(
            config.validation_files, encoding=config.encoding
        )
        return training_documents, validation_documents
    return split_documents(training_documents, config.validation_fraction)


def encode_documents(
    documents: Sequence[str],
    tokenizer: Tokenizer,
    *,
    add_eos_between_documents: bool = True,
) -> list[int]:
    """Encode documents and explicitly mark boundaries before packing."""

    if len(documents) > 1 and not add_eos_between_documents:
        raise ValueError("Packing multiple documents requires EOS boundaries")
    token_ids: list[int] = []
    for document in documents:
        token_ids.extend(tokenizer.encode(document, add_eos=add_eos_between_documents))
    return token_ids


class TokenBatcher:
    """Generate shifted next-token batches from one contiguous token stream."""

    def __init__(
        self, tokens: Sequence[int] | torch.Tensor, context_length: int, *, seed: int
    ) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        self.tokens = torch.as_tensor(tokens, dtype=torch.long, device="cpu")
        self.context_length = context_length
        if self.tokens.ndim != 1:
            raise ValueError("Token stream must be one-dimensional")
        if len(self.tokens) < context_length + 1:
            raise ValueError(
                f"Token stream needs at least {context_length + 1} tokens; "
                f"received {len(self.tokens)}"
            )
        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(seed)

    @property
    def max_start(self) -> int:
        return len(self.tokens) - self.context_length - 1

    def sample(
        self, batch_size: int, *, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a reproducible random training batch."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        starts = torch.randint(
            0,
            self.max_start + 1,
            (batch_size,),
            generator=self._generator,
        )
        x = torch.stack(
            [self.tokens[start : start + self.context_length] for start in starts]
        )
        y = torch.stack(
            [
                self.tokens[start + 1 : start + self.context_length + 1]
                for start in starts
            ]
        )
        return x.to(device), y.to(device)

    def rng_state(self) -> torch.Tensor:
        """Return the private sampling RNG state for exact checkpoint resume."""

        return self._generator.get_state()

    def set_rng_state(self, state: torch.Tensor) -> None:
        """Restore the private sampling RNG state."""

        self._generator.set_state(state.cpu())

    def sequential_batches(
        self,
        batch_size: int,
        *,
        max_batches: int | None = None,
        device: torch.device | str = "cpu",
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield deterministic, non-shuffled validation batches."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        starts = list(range(0, self.max_start + 1, self.context_length))
        for batches_yielded, offset in enumerate(range(0, len(starts), batch_size)):
            if max_batches is not None and batches_yielded >= max_batches:
                break
            batch_starts = starts[offset : offset + batch_size]
            x = torch.stack(
                [
                    self.tokens[start : start + self.context_length]
                    for start in batch_starts
                ]
            )
            y = torch.stack(
                [
                    self.tokens[start + 1 : start + self.context_length + 1]
                    for start in batch_starts
                ]
            )
            yield x.to(device), y.to(device)


def build_batchers(
    data_config: DataConfig,
    tokenizer: Tokenizer,
    *,
    context_length: int,
    seed: int,
) -> tuple[TokenBatcher, TokenBatcher, dict[str, int]]:
    """Load, split, encode, and wrap train/validation token streams."""

    training_documents, validation_documents = load_train_validation_documents(
        data_config
    )
    train_ids = encode_documents(
        training_documents,
        tokenizer,
        add_eos_between_documents=data_config.add_eos_between_documents,
    )
    validation_ids = encode_documents(
        validation_documents,
        tokenizer,
        add_eos_between_documents=data_config.add_eos_between_documents,
    )
    train_batcher = TokenBatcher(train_ids, context_length, seed=seed)
    validation_batcher = TokenBatcher(validation_ids, context_length, seed=seed + 1)
    stats = {
        "train_tokens": len(train_ids),
        "validation_tokens": len(validation_ids),
        "train_documents": len(training_documents),
        "validation_documents": len(validation_documents),
    }
    return train_batcher, validation_batcher, stats
