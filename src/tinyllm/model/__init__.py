"""Language model implementations and construction helpers."""

from __future__ import annotations

from typing import Any

from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.bigram import BigramLanguageModel
from tinyllm.model.gpt import StaticKVCache, TinyGPT


def build_model(config: ModelConfig) -> nn.Module:
    """Build the configured model after validating its vocabulary size."""

    config.validate()
    if config.type == "bigram":
        return BigramLanguageModel(config.vocab_size)
    if config.type == "gpt":
        return TinyGPT(config)
    raise ValueError(f"Unsupported model type: {config.type}")


def parameter_report(model: nn.Module) -> dict[str, Any]:
    """Return total, trainable, and top-level per-module parameter counts."""

    by_module: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        group = name.split(".", 1)[0]
        by_module[group] = by_module.get(group, 0) + parameter.numel()
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "by_module": by_module,
    }


__all__ = [
    "BigramLanguageModel",
    "StaticKVCache",
    "TinyGPT",
    "build_model",
    "parameter_report",
]
