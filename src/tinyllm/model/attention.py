"""Explicit causal multi-head self-attention implementation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tinyllm.config import ModelConfig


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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError("attention inputs must have shape [B, T, C]")
        batch_size, sequence_length, channels = inputs.shape
        if channels != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, received {channels}"
            )
        if sequence_length > self.context_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds context length "
                f"{self.context_length}"
            )

        # [B, T, 3C] -> three tensors of [B, H, T, D]
        queries, keys, values = self.qkv_projection(inputs).chunk(3, dim=-1)
        queries = self._split_heads(queries)
        keys = self._split_heads(keys)
        values = self._split_heads(values)

        # [B, H, T, D] @ [B, H, D, T] -> [B, H, T, T]
        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :sequence_length, :sequence_length]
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
        return self.residual_dropout(self.output_projection(attended))

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = tensor.shape
        return tensor.view(
            batch_size, sequence_length, self.n_heads, self.head_dim
        ).transpose(1, 2)
