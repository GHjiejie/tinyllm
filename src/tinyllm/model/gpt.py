"""Tiny decoder-only Transformer language model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.attention import KVCache, StaticLayerKVCache
from tinyllm.model.block import TransformerBlock

PastKeyValues = tuple[KVCache, ...]


@dataclass
class StaticKVCache:
    """Reusable fixed-capacity K/V storage for every TinyGPT layer."""

    layers: tuple[StaticLayerKVCache, ...]
    _length: int = 0

    @property
    def length(self) -> int:
        return self._length

    @property
    def capacity(self) -> int:
        if not self.layers:
            return 0
        return int(self.layers[0].keys.shape[2])

    @property
    def nbytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for layer in self.layers
            for tensor in (layer.keys, layer.values)
        )

    def reset(self) -> None:
        """Mark all storage reusable without reallocating or clearing it."""

        self._length = 0

    def _commit_length(self, length: int) -> None:
        self._length = length


class TinyGPT(nn.Module):
    """A readable GPT-2-style model with learned position embeddings."""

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
        past_key_values: PastKeyValues | StaticKVCache | None = None,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, PastKeyValues | StaticKVCache]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, T]")
        batch_size, sequence_length = input_ids.shape
        if sequence_length <= 0:
            raise ValueError("input_ids sequence length must be positive")
        if logits_to_keep is not None and not 1 <= logits_to_keep <= sequence_length:
            raise ValueError("logits_to_keep must be in [1, input sequence length]")
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        static_cache = (
            past_key_values if isinstance(past_key_values, StaticKVCache) else None
        )
        if static_cache is not None:
            if torch.is_grad_enabled():
                raise ValueError(
                    "Static KV cache is inference-only; use torch.inference_mode()"
                )
            static_layers, past_length = self._validate_static_kv_cache(
                static_cache, batch_size=batch_size, input_ids=input_ids
            )
            layer_caches: tuple[KVCache | None, ...] = tuple(None for _ in self.blocks)
        else:
            layer_caches, past_length = self._validate_past_key_values(
                past_key_values, batch_size=batch_size
            )
            static_layers = tuple(None for _ in self.blocks)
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
        for block, layer_cache, static_layer in zip(
            self.blocks, layer_caches, static_layers, strict=True
        ):
            block_result = block(
                hidden,
                past_key_value=layer_cache,
                static_key_value=static_layer,
                cache_position=past_length,
                use_cache=use_cache,
            )
            if use_cache:
                hidden, updated_cache = block_result
                if static_cache is not None:
                    if updated_cache is not static_layer:
                        raise RuntimeError("Static KV cache storage was replaced")
                else:
                    if not isinstance(updated_cache, tuple):
                        raise RuntimeError("Dynamic KV cache was not returned")
                    updated_caches.append(updated_cache)
            else:
                hidden = block_result
        hidden = self.final_norm(hidden)
        if logits_to_keep is not None:
            hidden = hidden[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden)
        if use_cache:
            if static_cache is not None:
                static_cache._commit_length(total_length)
                return logits, static_cache
            return logits, tuple(updated_caches)
        return logits

    def allocate_kv_cache(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> StaticKVCache:
        """Allocate reusable full-context K/V storage for inference."""

        if batch_size <= 0:
            raise ValueError("KV cache batch_size must be positive")
        parameter = next(self.parameters())
        cache_device = parameter.device if device is None else torch.device(device)
        cache_dtype = parameter.dtype if dtype is None else dtype
        if not cache_dtype.is_floating_point:
            raise ValueError("KV cache dtype must be floating point")
        if cache_device != parameter.device or cache_dtype != parameter.dtype:
            raise ValueError("KV cache device and dtype must match TinyGPT parameters")
        shape = (
            batch_size,
            self.config.n_heads,
            self.config.context_length,
            self.config.d_model // self.config.n_heads,
        )
        layers = tuple(
            StaticLayerKVCache(
                keys=torch.empty(shape, device=cache_device, dtype=cache_dtype),
                values=torch.empty(shape, device=cache_device, dtype=cache_dtype),
            )
            for _ in self.blocks
        )
        return StaticKVCache(layers=layers)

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

    def _validate_static_kv_cache(
        self,
        cache: StaticKVCache,
        *,
        batch_size: int,
        input_ids: torch.Tensor,
    ) -> tuple[tuple[StaticLayerKVCache, ...], int]:
        if len(cache.layers) != len(self.blocks):
            raise ValueError("Static KV cache must contain one cache per layer")
        if not 0 <= cache.length <= self.config.context_length:
            raise ValueError("Static KV cache length is outside its capacity")
        parameter = next(self.parameters())
        expected_shape = (
            batch_size,
            self.config.n_heads,
            self.config.context_length,
            self.config.d_model // self.config.n_heads,
        )
        for layer in cache.layers:
            if (
                layer.keys.shape != expected_shape
                or layer.values.shape != expected_shape
            ):
                raise ValueError("Static KV cache shape does not match TinyGPT")
            if (
                layer.keys.dtype != parameter.dtype
                or layer.values.dtype != parameter.dtype
            ):
                raise ValueError("Static KV cache dtype does not match TinyGPT")
            if (
                layer.keys.device != input_ids.device
                or layer.values.device != input_ids.device
                or parameter.device != input_ids.device
            ):
                raise ValueError("Static KV cache device does not match TinyGPT input")
        return cache.layers, cache.length

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
