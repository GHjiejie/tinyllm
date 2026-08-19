"""Explicit causal multi-head self-attention implementation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from tinyllm.config import ModelConfig

KVCache = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class StaticLayerKVCache:
    """Fixed-capacity K/V storage owned by one Transformer layer."""

    keys: torch.Tensor
    values: torch.Tensor


class CausalSelfAttention(nn.Module):
    """Compute scaled dot-product attention without fused attention helpers."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.context_length = config.context_length
        self.qkv_projection = nn.Linear(
            config.d_model, 3 * config.d_model, bias=config.bias
        )
        self.output_projection = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
        )
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        mask = torch.tril(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool)
        )
        self.register_buffer(
            "causal_mask", mask.view(1, 1, config.context_length, config.context_length)
        )

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        past_key_value: KVCache | None = None,
        static_key_value: StaticLayerKVCache | None = None,
        cache_position: int = 0,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache | StaticLayerKVCache]:
        if inputs.ndim != 3:
            raise ValueError("attention inputs must have shape [B, T, C]")
        batch_size, sequence_length, channels = inputs.shape
        if channels != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, received {channels}"
            )
        if sequence_length <= 0:
            raise ValueError("attention sequence length must be positive")
        if past_key_value is not None and static_key_value is not None:
            raise ValueError("Dynamic and static KV cache cannot be used together")
        if static_key_value is not None:
            if not use_cache:
                raise ValueError("Static KV cache requires use_cache=True")
            past_length = self._validate_static_key_value(
                static_key_value,
                cache_position=cache_position,
                batch_size=batch_size,
                dtype=inputs.dtype,
                device=inputs.device,
            )
        else:
            past_length = self._validate_past_key_value(
                past_key_value,
                batch_size=batch_size,
                dtype=inputs.dtype,
                device=inputs.device,
            )
        total_length = past_length + sequence_length
        if total_length > self.context_length:
            raise ValueError(
                f"Cached plus current sequence length {total_length} exceeds "
                f"context length {self.context_length}"
            )

        # [B, T, 3C] -> three tensors of [B, H, T, D]
        queries, keys, values = self.qkv_projection(inputs).chunk(3, dim=-1)
        queries = self._split_heads(queries)
        keys = self._split_heads(keys)
        values = self._split_heads(values)
        if static_key_value is not None:
            static_key_value.keys[:, :, past_length:total_length].copy_(keys)
            static_key_value.values[:, :, past_length:total_length].copy_(values)
            keys = static_key_value.keys[:, :, :total_length]
            values = static_key_value.values[:, :, :total_length]
        elif past_key_value is not None:
            past_keys, past_values = past_key_value
            keys = torch.cat((past_keys, keys), dim=-2)
            values = torch.cat((past_values, values), dim=-2)

        # [B, H, T_new, D] @ [B, H, D, T_total] -> [B, H, T_new, T_total]
        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, past_length:total_length, :total_length]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores.float(), dim=-1).to(dtype=queries.dtype)
        weights = self.attention_dropout(weights)

        # [B, H, T, T] @ [B, H, T, D] -> [B, H, T, D]
        attended = weights @ values
        attended = (
            attended.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, channels)
        )
        output = self.residual_dropout(self.output_projection(attended))
        if use_cache:
            if static_key_value is not None:
                return output, static_key_value
            return output, (keys, values)
        return output

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(
            batch_size, sequence_length, self.n_heads, self.head_dim
        ).transpose(1, 2)

    def _validate_past_key_value(
        self,
        past_key_value: KVCache | None,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> int:
        if past_key_value is None:
            return 0
        if not isinstance(past_key_value, tuple) or len(past_key_value) != 2:
            raise ValueError("past_key_value must be a (key, value) tuple")
        keys, values = past_key_value
        if keys.shape != values.shape or keys.ndim != 4:
            raise ValueError("Cached key/value must share shape [B, H, T, D]")
        expected_prefix = (batch_size, self.n_heads)
        if keys.shape[:2] != expected_prefix or keys.shape[3] != self.head_dim:
            raise ValueError("Cached key/value shape is incompatible with attention")
        if keys.dtype != dtype or values.dtype != dtype:
            raise ValueError("Cached key/value dtype does not match current input")
        if keys.device != device or values.device != device:
            raise ValueError("Cached key/value device does not match current input")
        return int(keys.shape[2])

    def _validate_static_key_value(
        self,
        cache: StaticLayerKVCache,
        *,
        cache_position: int,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> int:
        if cache_position < 0:
            raise ValueError("Static KV cache position cannot be negative")
        keys, values = cache.keys, cache.values
        expected_shape = (
            batch_size,
            self.n_heads,
            self.context_length,
            self.head_dim,
        )
        if keys.shape != expected_shape or values.shape != expected_shape:
            raise ValueError("Static KV cache shape is incompatible with attention")
        if keys.dtype != dtype or values.dtype != dtype:
            raise ValueError("Static KV cache dtype does not match current input")
        if keys.device != device or values.device != device:
            raise ValueError("Static KV cache device does not match current input")
        return cache_position
