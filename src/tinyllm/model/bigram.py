"""A one-token-context language-model baseline."""

from __future__ import annotations

import torch
from torch import nn


class BigramLanguageModel(nn.Module):
    """Predict the next token using only the current token ID."""

    supports_kv_cache = False

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, T]")
        return self.token_embedding(input_ids)
