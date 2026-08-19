"""Pre-norm Transformer block."""

from __future__ import annotations

import torch
from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.attention import (
    CausalSelfAttention,
    KVCache,
    StaticLayerKVCache,
)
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

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        past_key_value: KVCache | None = None,
        static_key_value: StaticLayerKVCache | None = None,
        cache_position: int = 0,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache | StaticLayerKVCache]:
        attention_result = self.attention(
            self.attention_norm(inputs),
            past_key_value=past_key_value,
            static_key_value=static_key_value,
            cache_position=cache_position,
            use_cache=use_cache,
        )
        if use_cache:
            attention_output, updated_cache = attention_result
        else:
            attention_output = attention_result
            updated_cache = None
        inputs = inputs + attention_output
        inputs = inputs + self.mlp(self.mlp_norm(inputs))
        if use_cache:
            if updated_cache is None:
                raise RuntimeError("Attention did not return a requested KV cache")
            return inputs, updated_cache
        return inputs
