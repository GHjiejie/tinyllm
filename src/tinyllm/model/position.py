"""Rotary position embedding reference implementation."""

from __future__ import annotations

import torch
from torch import nn


def apply_rotary_embedding(
    tensor: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
) -> torch.Tensor:
    """Rotate adjacent even/odd channels of ``tensor`` in float32."""

    if tensor.ndim != 4:
        raise ValueError("RoPE input must have shape [B, H, T, D]")
    if tensor.shape[-1] % 2 != 0:
        raise ValueError("RoPE requires an even head dimension")
    if cosine.shape != sine.shape or cosine.ndim != 2:
        raise ValueError("RoPE cosine/sine must share shape [T, D/2]")
    if cosine.shape != (tensor.shape[-2], tensor.shape[-1] // 2):
        raise ValueError("RoPE frequencies do not match input shape")

    source = tensor.float()
    even = source[..., 0::2]
    odd = source[..., 1::2]
    cosine = cosine[None, None, :, :].float()
    sine = sine[None, None, :, :].float()
    rotated = torch.stack(
        (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
    ).flatten(start_dim=-2)
    return rotated.to(dtype=tensor.dtype)


class RotaryEmbedding(nn.Module):
    """Generate RoPE frequencies for arbitrary monotonic global positions."""

    def __init__(self, head_dim: int, *, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("RoPE head dimension must be positive and even")
        if base <= 1:
            raise ValueError("RoPE base must be greater than 1")
        self.head_dim = head_dim
        self.base = float(base)
        inverse_frequency = self.base ** (
            -torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )
        self.register_buffer("inverse_frequency", inverse_frequency, persistent=False)

    def frequencies(
        self, positions: torch.Tensor, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim != 1:
            raise ValueError("RoPE positions must be one-dimensional")
        if positions.numel() == 0:
            raise ValueError("RoPE positions cannot be empty")
        if positions.dtype == torch.bool or positions.is_floating_point():
            raise ValueError("RoPE positions must be integer values")
        if bool(torch.any(positions < 0)):
            raise ValueError("RoPE positions cannot be negative")
        angles = positions.to(device=device, dtype=torch.float32)[:, None]
        angles = (
            angles
            * self.inverse_frequency.to(device=device, dtype=torch.float32)[None, :]
        )
        return torch.cos(angles), torch.sin(angles)

    def forward(self, tensor: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cosine, sine = self.frequencies(positions, device=tensor.device)
        return apply_rotary_embedding(tensor, cosine, sine)


__all__ = ["RotaryEmbedding", "apply_rotary_embedding"]
