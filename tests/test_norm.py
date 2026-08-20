from __future__ import annotations

import pytest
import torch

from tinyllm.config import ModelConfig
from tinyllm.model import TinyGPT
from tinyllm.model.norm import RMSNorm


def test_rmsnorm_forward_matches_float32_reference() -> None:
    torch.manual_seed(10)
    inputs = torch.randn(3, 5, dtype=torch.float64)
    norm = RMSNorm(5, epsilon=1.0e-6).double()
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 5, dtype=torch.float64))
    expected = inputs.float()
    expected = expected * torch.rsqrt(
        expected.pow(2).mean(dim=-1, keepdim=True) + 1.0e-6
    )
    expected = expected.to(inputs.dtype) * norm.weight
    torch.testing.assert_close(norm(inputs), expected)


def test_rmsnorm_backward_matches_reference() -> None:
    torch.manual_seed(11)
    actual_inputs = torch.randn(2, 3, 4, requires_grad=True)
    reference_inputs = actual_inputs.detach().clone().requires_grad_(True)
    norm = RMSNorm(4, epsilon=1.0e-5)
    reference_weight = norm.weight.detach().clone().requires_grad_(True)

    norm(actual_inputs).sum().backward()
    variance = reference_inputs.float().pow(2).mean(dim=-1, keepdim=True)
    reference = reference_inputs.float() * torch.rsqrt(variance + 1.0e-5)
    (reference.to(reference_inputs.dtype) * reference_weight).sum().backward()

    torch.testing.assert_close(actual_inputs.grad, reference_inputs.grad)
    torch.testing.assert_close(norm.weight.grad, reference_weight.grad)


def test_rmsnorm_has_no_bias_and_preserves_scaled_direction() -> None:
    norm = RMSNorm(4)
    inputs = torch.tensor([[1.0, -2.0, 3.0, -4.0]])
    first = norm(inputs)
    second = norm(inputs * 7.0)
    torch.testing.assert_close(first, second, atol=1.0e-5, rtol=1.0e-5)
    assert dict(norm.named_parameters()).keys() == {"weight"}


def test_rmsnorm_is_used_in_every_configured_position() -> None:
    config = ModelConfig(
        type="gpt",
        vocab_size=16,
        context_length=8,
        n_layers=2,
        d_model=16,
        n_heads=4,
        d_ff=24,
        norm_type="rmsnorm",
    )
    model = TinyGPT(config)
    assert isinstance(model.final_norm, RMSNorm)
    assert all(isinstance(block.attention_norm, RMSNorm) for block in model.blocks)
    assert all(isinstance(block.mlp_norm, RMSNorm) for block in model.blocks)


def test_rmsnorm_rejects_invalid_construction_and_unknown_factory_value() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        RMSNorm(0)
    with pytest.raises(ValueError, match="epsilon"):
        RMSNorm(4, epsilon=0)
    config = ModelConfig(type="gpt", vocab_size=8, d_model=8, n_heads=2)
    object.__setattr__(config, "norm_type", "unknown")
    from tinyllm.model.norm import build_norm

    with pytest.raises(ValueError, match="Unsupported"):
        build_norm(config)
