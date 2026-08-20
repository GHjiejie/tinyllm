"""Tiny decoder-only Transformer language model."""

from __future__ import annotations

import torch
from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.attention import KVCache
from tinyllm.model.block import TransformerBlock
from tinyllm.model.norm import build_norm


class PastKeyValues(tuple[KVCache, ...]):
    """Tuple-compatible layered Cache carrying the next global position."""

    next_position: int
    position_encoding: str

    def __new__(
        cls,
        layers: tuple[KVCache, ...] | list[KVCache],
        *,
        next_position: int,
        position_encoding: str,
    ) -> PastKeyValues:
        instance = super().__new__(cls, tuple(layers))
        instance.next_position = int(next_position)
        instance.position_encoding = position_encoding
        return instance

    def with_layers(self, layers: tuple[KVCache, ...]) -> PastKeyValues:
        """Replace Cache tensors while retaining their global position identity."""

        return PastKeyValues(
            layers,
            next_position=self.next_position,
            position_encoding=self.position_encoding,
        )


class TinyGPT(nn.Module):
    """A readable GPT model with independently configurable modern components."""

    supports_kv_cache = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        if config.type != "gpt":
            raise ValueError("TinyGPT requires model.type='gpt'")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        if config.position_encoding == "learned":
            self.position_embedding = nn.Embedding(
                config.context_length, config.d_model
            )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = build_norm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialize_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        position_offset: int = 0,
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
        layer_caches, past_length, cached_next_position = (
            self._validate_past_key_values(past_key_values, batch_size=batch_size)
        )
        total_length = past_length + sequence_length
        long_rope_reference = (
            self.config.position_encoding == "rope"
            and past_key_values is None
            and not use_cache
        )
        if total_length > self.config.context_length and not long_rope_reference:
            raise ValueError(
                f"Cached plus current sequence length {total_length} exceeds "
                f"context length {self.config.context_length}"
            )
        resolved_offset = self._resolve_position_offset(
            position_offset,
            past_length=past_length,
            sequence_length=sequence_length,
            cached_next_position=cached_next_position,
        )
        positions = torch.arange(
            resolved_offset,
            resolved_offset + sequence_length,
            device=input_ids.device,
        )
        hidden = self.token_embedding(input_ids)
        attention_positions: torch.Tensor | None = None
        if self.config.position_encoding == "learned":
            hidden = hidden + self.position_embedding(positions)
        else:
            attention_positions = positions
        hidden = self.embedding_dropout(hidden)
        updated_caches: list[KVCache] = []
        for block, layer_cache in zip(self.blocks, layer_caches, strict=True):
            block_result = block(
                hidden,
                positions=attention_positions,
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
            return logits, PastKeyValues(
                updated_caches,
                next_position=resolved_offset + sequence_length,
                position_encoding=self.config.position_encoding,
            )
        return logits

    def _resolve_position_offset(
        self,
        position_offset: int,
        *,
        past_length: int,
        sequence_length: int,
        cached_next_position: int | None,
    ) -> int:
        if isinstance(position_offset, bool) or not isinstance(position_offset, int):
            raise ValueError("position_offset must be an integer")
        if position_offset < 0:
            raise ValueError("position_offset cannot be negative")
        if (
            self.config.position_encoding == "rope"
            and cached_next_position is not None
            and position_offset == 0
        ):
            raise ValueError(
                "RoPE cached decode requires an explicit non-zero position_offset"
            )
        if (
            self.config.position_encoding == "rope"
            and cached_next_position is not None
            and position_offset != cached_next_position
        ):
            raise ValueError(
                "RoPE position_offset does not match the Cache next position"
            )
        # A zero offset with a learned-position cache is the v0.2 spelling.
        if past_length and position_offset == 0:
            if self.config.position_encoding == "learned":
                position_offset = past_length
            else:
                raise ValueError(
                    "RoPE cached decode requires an explicit non-zero position_offset"
                )
        if past_length:
            if self.config.position_encoding == "learned":
                if position_offset != past_length:
                    raise ValueError(
                        "Learned-position cache requires position_offset to match "
                        "the cached length"
                    )
            elif position_offset < past_length:
                raise ValueError(
                    "RoPE position_offset is incompatible with cached positions"
                )
        if (
            self.config.position_encoding == "learned"
            and position_offset + sequence_length > self.config.context_length
        ):
            raise ValueError("Learned positions exceed the configured context")
        return position_offset

    def _validate_past_key_values(
        self,
        past_key_values: PastKeyValues | None,
        *,
        batch_size: int,
    ) -> tuple[tuple[KVCache | None, ...], int, int | None]:
        if past_key_values is None:
            return tuple(None for _ in self.blocks), 0, None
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
        past_length = lengths.pop()
        cached_next_position: int | None = None
        if isinstance(past_key_values, PastKeyValues):
            if past_key_values.position_encoding != self.config.position_encoding:
                raise ValueError("Cache position encoding does not match the model")
            cached_next_position = past_key_values.next_position
            if cached_next_position < past_length:
                raise ValueError("Cache next position is incompatible with its length")
        return tuple(past_key_values), past_length, cached_next_position

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
