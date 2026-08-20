"""Tiny decoder-only Transformer language model."""

from __future__ import annotations

import torch
from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.attention import KVCache
from tinyllm.model.block import TransformerBlock

PastKeyValues = tuple[KVCache, ...]


class TinyGPT(nn.Module):
    """A readable GPT-2-style model with learned position embeddings."""

    supports_kv_cache = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        if config.type != "gpt":
            raise ValueError("TinyGPT requires model.type='gpt'")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(
            config.d_model, elementwise_affine=True, bias=config.bias
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: PastKeyValues | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, PastKeyValues]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, T]")
        batch_size, sequence_length = input_ids.shape
        if sequence_length <= 0:
            raise ValueError("input_ids sequence length must be positive")
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        layer_caches, past_length = self._validate_past_key_values(
            past_key_values, batch_size=batch_size
        )
        total_length = past_length + sequence_length
        if total_length > self.config.context_length:
            raise ValueError(
                f"Cached plus current sequence length {total_length} exceeds "
                f"context length {self.config.context_length}"
            )
        positions = torch.arange(past_length, total_length, device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)
        updated_caches: list[KVCache] = []
        for block, layer_cache in zip(self.blocks, layer_caches, strict=True):
            block_result = block(
                hidden,
                past_key_value=layer_cache,
                use_cache=use_cache,
            )
            if use_cache:
                hidden, updated_cache = block_result
                updated_caches.append(updated_cache)
            else:
                hidden = block_result
        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden)
        if use_cache:
            return logits, tuple(updated_caches)
        return logits

    def _validate_past_key_values(
        self,
        past_key_values: PastKeyValues | None,
        *,
        batch_size: int,
    ) -> tuple[tuple[KVCache | None, ...], int]:
        if past_key_values is None:
            return tuple(None for _ in self.blocks), 0
        if len(past_key_values) != len(self.blocks):
            raise ValueError("past_key_values must contain one cache per layer")
        lengths: set[int] = set()
        for key, value in past_key_values:
            if key.shape != value.shape or key.ndim != 4:
                raise ValueError("Each layer cache must contain matching 4D K/V")
            if key.shape[0] != batch_size:
                raise ValueError("Layer cache batch size does not match input")
            lengths.add(int(key.shape[2]))
        if len(lengths) != 1:
            raise ValueError("All layer caches must have the same sequence length")
        return tuple(past_key_values), lengths.pop()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
