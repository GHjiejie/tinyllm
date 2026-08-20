"""Normalization layers used by TinyGPT blocks."""

from __future__ import annotations

import torch
from torch import nn

from tinyllm.config import ModelConfig


class RMSNorm(nn.Module):
    """Root-mean-square normalization with float32 statistics."""

    def __init__(self, dimensions: int, *, epsilon: float = 1.0e-5) -> None:
        super().__init__()
        if dimensions <= 0:
            raise ValueError("RMSNorm dimensions must be positive")
        if epsilon <= 0:
            raise ValueError("RMSNorm epsilon must be positive")
        self.epsilon = float(epsilon)
        self.weight = nn.Parameter(torch.ones(dimensions))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        variance = inputs.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = inputs.float() * torch.rsqrt(variance + self.epsilon)
        return normalized.to(dtype=inputs.dtype) * self.weight


def build_norm(config: ModelConfig) -> nn.Module:
    """Build the configured normalization while preserving classic names/shapes."""

    if config.norm_type == "layernorm":
        return nn.LayerNorm(
            config.d_model,
            eps=config.norm_epsilon,
            elementwise_affine=True,
            bias=config.bias,
        )
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.d_model, epsilon=config.norm_epsilon)
    raise ValueError(f"Unsupported normalization: {config.norm_type}")


__all__ = ["RMSNorm", "build_norm"]
