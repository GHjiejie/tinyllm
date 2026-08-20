"""Language model implementations and construction helpers."""

from __future__ import annotations

from typing import Any

from torch import nn

from tinyllm.config import ModelConfig
from tinyllm.model.bigram import BigramLanguageModel
from tinyllm.model.gpt import TinyGPT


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


def kv_cache_nbytes(past_key_values: object) -> int:
    """Return the exact bytes occupied by all tensors in a layered KV cache."""

    return sum(kv_cache_layer_nbytes(past_key_values))


def kv_cache_layer_nbytes(past_key_values: object) -> tuple[int, ...]:
    """Return exact K/V tensor bytes for each Cache layer."""

    if past_key_values is None:
        return ()
    return tuple(
        keys.numel() * keys.element_size() + values.numel() * values.element_size()
        for keys, values in past_key_values
    )


def architecture_report(
    model: nn.Module, *, batch_size: int = 1, cache_length: int | None = None
) -> dict[str, Any]:
    """Describe configurable architecture and theoretical full-cache memory."""

    config = getattr(model, "config", None)
    if not isinstance(config, ModelConfig) or config.type != "gpt":
        return {
            "model_type": "bigram",
            "norm_type": None,
            "position_encoding": None,
            "mlp_type": None,
            "n_heads": None,
            "n_kv_heads": None,
            "query_to_kv_group_size": None,
            "position_parameters": 0,
            "theoretical_kv_cache_bytes_per_layer": 0,
            "theoretical_kv_cache_bytes_all_layers": 0,
            "actual_kv_cache_bytes_per_layer": (),
            "actual_kv_cache_bytes_all_layers": 0,
        }
    if config.n_kv_heads is None:
        raise RuntimeError("ModelConfig n_kv_heads is not normalized")
    length = config.context_length if cache_length is None else cache_length
    if batch_size <= 0 or length < 0:
        raise ValueError("Cache report batch size/length is invalid")
    parameter = next(model.parameters())
    head_dim = config.d_model // config.n_heads
    per_layer = (
        2
        * batch_size
        * config.n_kv_heads
        * length
        * head_dim
        * parameter.element_size()
    )
    position_parameters = (
        model.position_embedding.weight.numel()
        if hasattr(model, "position_embedding")
        else 0
    )
    return {
        "model_type": config.type,
        "norm_type": config.norm_type,
        "position_encoding": config.position_encoding,
        "mlp_type": config.mlp_type,
        "n_heads": config.n_heads,
        "n_kv_heads": config.n_kv_heads,
        "query_to_kv_group_size": config.n_heads // config.n_kv_heads,
        "position_parameters": position_parameters,
        "theoretical_kv_cache_bytes_per_layer": per_layer,
        "theoretical_kv_cache_bytes_all_layers": per_layer * config.n_layers,
        "actual_kv_cache_bytes_per_layer": tuple(0 for _ in range(config.n_layers)),
        "actual_kv_cache_bytes_all_layers": 0,
        "cache_batch_size": batch_size,
        "cache_length": length,
        "cache_dtype": str(parameter.dtype),
    }


__all__ = [
    "BigramLanguageModel",
    "TinyGPT",
    "architecture_report",
    "build_model",
    "kv_cache_layer_nbytes",
    "kv_cache_nbytes",
    "parameter_report",
]
