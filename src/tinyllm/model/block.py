"""Pre-norm Transformer block."""

from __future__ import annotations

import torch
from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.attention import CausalSelfAttention
from tinyllm.model.mlp import MLP


class TransformerBlock(nn.Module):
    """Apply pre-norm causal attention and MLP residual branches."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(
            config.d_model, elementwise_affine=True, bias=config.bias
        )
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(
            config.d_model, elementwise_affine=True, bias=config.bias
        )
        self.mlp = MLP(config)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs + self.attention(self.attention_norm(inputs))
        return inputs + self.mlp(self.mlp_norm(inputs))
