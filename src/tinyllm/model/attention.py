"""Explicit causal MHA/GQA self-attention implementation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.position import RotaryEmbedding

KVCache = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    """Compute scaled dot-product attention without fused attention helpers."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if config.n_kv_heads is None or config.n_heads % config.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.query_to_kv_group_size = config.n_heads // config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.context_length = config.context_length
        self.position_encoding = config.position_encoding

        # Preserve v0.2 parameter names and shapes for the classic MHA path.
        if self.n_kv_heads == self.n_heads:
            self.qkv_projection = nn.Linear(
                config.d_model, 3 * config.d_model, bias=config.bias
            )
        else:
            self.query_projection = nn.Linear(
                config.d_model, self.n_heads * self.head_dim, bias=config.bias
            )
            self.key_projection = nn.Linear(
                config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias
            )
            self.value_projection = nn.Linear(
                config.d_model, self.n_kv_heads * self.head_dim, bias=config.bias
            )
        self.output_projection = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
        )
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.rotary = (
            RotaryEmbedding(self.head_dim, base=config.rope_base)
            if config.position_encoding == "rope"
            else None
        )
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
        positions: torch.Tensor | None = None,
        past_key_value: KVCache | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        if inputs.ndim != 3:
            raise ValueError("attention inputs must have shape [B, T, C]")
        batch_size, sequence_length, channels = inputs.shape
        if channels != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, received {channels}"
            )
        if sequence_length <= 0:
            raise ValueError("attention sequence length must be positive")
        past_length = self._validate_past_key_value(
            past_key_value,
            batch_size=batch_size,
            dtype=inputs.dtype,
            device=inputs.device,
        )
        total_length = past_length + sequence_length
        long_rope_reference = (
            self.position_encoding == "rope"
            and past_key_value is None
            and not use_cache
        )
        if total_length > self.context_length and not long_rope_reference:
            raise ValueError(
                f"Cached plus current sequence length {total_length} exceeds "
                f"context length {self.context_length}"
            )

        queries, keys, values = self._project(inputs)
        if self.rotary is not None:
            if positions is None or positions.shape != (sequence_length,):
                raise ValueError("RoPE attention requires one position per token")
            queries = self.rotary(queries, positions)
            keys = self.rotary(keys, positions)
        elif positions is not None:
            raise ValueError("Positions are only passed to RoPE attention")

        if past_key_value is not None:
            past_keys, past_values = past_key_value
            keys = torch.cat((past_keys, keys), dim=-2)
            values = torch.cat((past_values, values), dim=-2)
        updated_cache = (keys, values)

        attention_keys = self._expand_kv_heads(keys)
        attention_values = self._expand_kv_heads(values)
        scores = queries @ attention_keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        if total_length <= self.context_length:
            mask = self.causal_mask[:, :, past_length:total_length, :total_length]
        else:
            query_indices = torch.arange(
                past_length, total_length, device=inputs.device
            )[:, None]
            key_indices = torch.arange(total_length, device=inputs.device)[None, :]
            mask = key_indices <= query_indices
            mask &= key_indices >= query_indices - self.context_length + 1
            mask = mask[None, None, :, :]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores.float(), dim=-1).to(dtype=queries.dtype)
        weights = self.attention_dropout(weights)

        attended = weights @ attention_values
        attended = (
            attended.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, channels)
        )
        output = self.residual_dropout(self.output_projection(attended))
        if use_cache:
            return output, updated_cache
        return output

    def _project(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.n_kv_heads == self.n_heads:
            queries, keys, values = self.qkv_projection(inputs).chunk(3, dim=-1)
        else:
            queries = self.query_projection(inputs)
            keys = self.key_projection(inputs)
            values = self.value_projection(inputs)
        return (
            self._split_heads(queries, self.n_heads),
            self._split_heads(keys, self.n_kv_heads),
            self._split_heads(values, self.n_kv_heads),
        )

    def _split_heads(self, tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(
            batch_size, sequence_length, n_heads, self.head_dim
        ).transpose(1, 2)

    def _expand_kv_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.query_to_kv_group_size == 1:
            return tensor
        return torch.repeat_interleave(tensor, self.query_to_kv_group_size, dim=1)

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
            raise ValueError("Cached key/value must share shape [B, H_kv, T, D]")
        expected_prefix = (batch_size, self.n_kv_heads)
        if keys.shape[:2] != expected_prefix or keys.shape[3] != self.head_dim:
            raise ValueError("Cached key/value shape is incompatible with attention")
        if keys.dtype != dtype or values.dtype != dtype:
            raise ValueError("Cached key/value dtype does not match current input")
        if keys.device != device or values.device != device:
            raise ValueError("Cached key/value device does not match current input")
        return int(keys.shape[2])
