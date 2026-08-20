from __future__ import annotations

import math

import pytest
import torch

from tinyllm.config import ModelConfig
from tinyllm.model import TinyGPT, architecture_report, kv_cache_nbytes
from tinyllm.model.attention import CausalSelfAttention


def _config(n_kv_heads: int, **changes: object) -> ModelConfig:
    values: dict[str, object] = {
        "type": "gpt",
        "vocab_size": 24,
        "context_length": 8,
        "n_layers": 2,
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": n_kv_heads,
        "d_ff": 48,
        "dropout": 0.0,
        "bias": True,
    }
    values.update(changes)
    return ModelConfig(**values)


def test_mha_boundary_preserves_classic_combined_projection() -> None:
    attention = CausalSelfAttention(_config(4)).eval()
    inputs = torch.randn(2, 5, 32)
    actual = attention(inputs)

    queries, keys, values = attention.qkv_projection(inputs).chunk(3, dim=-1)
    queries = attention._split_heads(queries, 4)
    keys = attention._split_heads(keys, 4)
    values = attention._split_heads(values, 4)
    scores = queries @ keys.transpose(-2, -1) / math.sqrt(8)
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))[None, None]
    weights = torch.softmax(
        scores.masked_fill(~mask, torch.finfo(scores.dtype).min).float(), dim=-1
    ).to(scores.dtype)
    reference = weights @ values
    reference = reference.transpose(1, 2).contiguous().view(2, 5, 32)
    reference = attention.output_projection(reference)
    torch.testing.assert_close(actual, reference)
    assert hasattr(attention, "qkv_projection")
    assert not hasattr(attention, "query_projection")


@pytest.mark.parametrize("n_kv_heads", [1, 2])
def test_gqa_matches_explicit_kv_head_replication(n_kv_heads: int) -> None:
    torch.manual_seed(31)
    attention = CausalSelfAttention(_config(n_kv_heads, bias=False)).eval()
    inputs = torch.randn(2, 6, 32, requires_grad=True)
    actual = attention(inputs)

    queries = attention._split_heads(attention.query_projection(inputs), 4)
    keys = attention._split_heads(
        attention.key_projection(inputs), n_kv_heads
    ).repeat_interleave(4 // n_kv_heads, dim=1)
    values = attention._split_heads(
        attention.value_projection(inputs), n_kv_heads
    ).repeat_interleave(4 // n_kv_heads, dim=1)
    scores = queries @ keys.transpose(-2, -1) / math.sqrt(8)
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool))[None, None]
    weights = torch.softmax(
        scores.masked_fill(~mask, torch.finfo(scores.dtype).min).float(), dim=-1
    ).to(scores.dtype)
    reference = (weights @ values).transpose(1, 2).contiguous().view(2, 6, 32)
    reference = attention.output_projection(reference)
    torch.testing.assert_close(actual, reference)

    actual.square().mean().backward()
    assert attention.query_projection.weight.grad is not None
    assert attention.key_projection.weight.grad is not None
    assert attention.value_projection.weight.grad is not None


@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
def test_mqa_gqa_mha_cache_shapes_and_exact_bytes(n_kv_heads: int) -> None:
    model = TinyGPT(_config(n_kv_heads)).eval()
    _, cache = model(torch.tensor([[1, 2, 3, 4, 5]]), use_cache=True)
    for keys, values in cache:
        assert keys.shape == values.shape == (1, n_kv_heads, 5, 8)
    expected = 2 * 2 * n_kv_heads * 5 * 8 * 4
    assert kv_cache_nbytes(cache) == expected

    theoretical = architecture_report(model, cache_length=5)
    assert theoretical["theoretical_kv_cache_bytes_all_layers"] == expected
    assert theoretical["actual_kv_cache_bytes_per_layer"] == (0, 0)


def test_gqa_cache_bytes_are_exact_fraction_of_mha() -> None:
    mha = TinyGPT(_config(4)).eval()
    gqa = TinyGPT(_config(2)).eval()
    inputs = torch.tensor([[1, 2, 3, 4]])
    _, mha_cache = mha(inputs, use_cache=True)
    _, gqa_cache = gqa(inputs, use_cache=True)
    assert kv_cache_nbytes(gqa_cache) * 2 == kv_cache_nbytes(mha_cache)


def test_gqa_rejects_invalid_cache_heads_dtype_and_device() -> None:
    model = TinyGPT(_config(2)).eval()
    tokens = torch.tensor([[1, 2]])
    _, cache = model(tokens, use_cache=True)
    wrong_heads = tuple((key[:, :1], value[:, :1]) for key, value in cache)
    with pytest.raises(ValueError, match="shape"):
        model(tokens[:, :1], past_key_values=wrong_heads, use_cache=True)
    wrong_dtype = tuple((key.double(), value.double()) for key, value in cache)
    with pytest.raises(ValueError, match="dtype"):
        model(tokens[:, :1], past_key_values=wrong_dtype, use_cache=True)
    wrong_device = tuple(
        (key.to(device="meta"), value.to(device="meta")) for key, value in cache
    )
    with pytest.raises(ValueError, match="device"):
        model(tokens[:, :1], past_key_values=wrong_device, use_cache=True)
