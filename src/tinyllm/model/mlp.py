"""Feed-forward network used inside a Transformer block."""

from __future__ import annotations

import torch
from torch import nn

from tinyllm.config import ModelConfig


class MLP(nn.Module):
    """GPT-style Linear -> GELU -> Linear projection."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.up_projection = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.activation = nn.GELU()
        self.down_projection = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.dropout(
            self.down_projection(self.activation(self.up_projection(inputs)))
        )
