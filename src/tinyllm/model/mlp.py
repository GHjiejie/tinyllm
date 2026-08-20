"""Feed-forward network used inside a Transformer block."""

from __future__ import annotations

import torch
from torch import nn

from tinyllm.config import ModelConfig


class MLP(nn.Module):
    """Configurable GELU feed-forward network or SwiGLU network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.mlp_type = config.mlp_type
        if config.mlp_type == "gelu":
            self.up_projection = nn.Linear(
                config.d_model, config.d_ff, bias=config.bias
            )
            self.activation = nn.GELU()
        elif config.mlp_type == "swiglu":
            self.gate_projection = nn.Linear(
                config.d_model, config.d_ff, bias=config.bias
            )
            self.value_projection = nn.Linear(
                config.d_model, config.d_ff, bias=config.bias
            )
            self.activation = nn.SiLU()
        else:
            raise ValueError(f"Unsupported MLP type: {config.mlp_type}")
        self.down_projection = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.mlp_type == "gelu":
            hidden = self.activation(self.up_projection(inputs))
        else:
            hidden = self.activation(self.gate_projection(inputs))
            hidden = hidden * self.value_projection(inputs)
        return self.dropout(self.down_projection(hidden))
