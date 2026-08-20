from __future__ import annotations

import itertools
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tinyllm.checkpoint import load_checkpoint, resume_environment, save_checkpoint
from tinyllm.config import ModelConfig
from tinyllm.model import TinyGPT, parameter_report
from tinyllm.model.mlp import MLP
from tinyllm.tokenizer.char import CharTokenizer
from tinyllm.train import language_model_loss


def _modern_config(**changes: object) -> ModelConfig:
    values: dict[str, object] = {
        "type": "gpt",
        "vocab_size": 16,
        "context_length": 8,
        "n_layers": 1,
        "d_model": 16,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 24,
        "dropout": 0.0,
        "bias": False,
        "norm_type": "rmsnorm",
        "position_encoding": "rope",
        "mlp_type": "swiglu",
    }
    values.update(changes)
    return ModelConfig(**values)


def _expected_parameters(config: ModelConfig) -> int:
    d_model = config.d_model
    d_ff = config.d_ff
    head_dim = d_model // config.n_heads
    if config.n_kv_heads is None:
        raise AssertionError("n_kv_heads must be normalized")
    kv_width = config.n_kv_heads * head_dim
    bias = int(config.bias)

    embeddings = config.vocab_size * d_model
    position = (
        config.context_length * d_model if config.position_encoding == "learned" else 0
    )
    norm = d_model + (d_model * bias if config.norm_type == "layernorm" else 0)
    if config.n_kv_heads == config.n_heads:
        input_attention = 3 * d_model * d_model + 3 * d_model * bias
    else:
        input_attention = (
            d_model * d_model + 2 * d_model * kv_width + (d_model + 2 * kv_width) * bias
        )
    output_attention = d_model * d_model + d_model * bias
    mlp_projections = (2 if config.mlp_type == "gelu" else 3) * d_model * d_ff
    mlp_biases = (
        (d_ff + d_model) * bias
        if config.mlp_type == "gelu"
        else (2 * d_ff + d_model) * bias
    )
    block = 2 * norm + input_attention + output_attention + mlp_projections + mlp_biases
    lm_head = 0 if config.tie_embeddings else config.vocab_size * d_model
    return embeddings + position + config.n_layers * block + norm + lm_head


def test_swiglu_forward_and_both_branch_gradients_match_reference() -> None:
    torch.manual_seed(40)
    mlp = MLP(_modern_config())
    inputs = torch.randn(2, 3, 16, requires_grad=True)
    actual = mlp(inputs)
    reference = mlp.down_projection(
        F.silu(mlp.gate_projection(inputs)) * mlp.value_projection(inputs)
    )
    torch.testing.assert_close(actual, reference)
    actual.sum().backward()
    assert torch.count_nonzero(mlp.gate_projection.weight.grad) > 0
    assert torch.count_nonzero(mlp.value_projection.weight.grad) > 0
    assert mlp.gate_projection.bias is None
    assert mlp.value_projection.bias is None
    assert mlp.down_projection.bias is None


def test_swiglu_bias_and_output_dropout_follow_common_model_config() -> None:
    torch.manual_seed(401)
    mlp = MLP(_modern_config(bias=True, dropout=0.5))
    assert mlp.gate_projection.bias is not None
    assert mlp.value_projection.bias is not None
    assert mlp.down_projection.bias is not None
    inputs = torch.randn(4, 5, 16)
    mlp.eval()
    evaluation = mlp(inputs)
    mlp.train()
    torch.manual_seed(402)
    training = mlp(inputs)
    assert not torch.equal(training, evaluation)


def test_modern_components_are_independently_configurable() -> None:
    for norm_type, position_encoding, mlp_type, n_kv_heads in itertools.product(
        ("layernorm", "rmsnorm"),
        ("learned", "rope"),
        ("gelu", "swiglu"),
        (1, 2, 4),
    ):
        model = TinyGPT(
            _modern_config(
                norm_type=norm_type,
                position_encoding=position_encoding,
                mlp_type=mlp_type,
                n_kv_heads=n_kv_heads,
            )
        )
        assert model(torch.tensor([[1, 2, 3]])).shape == (1, 3, 16)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("norm_type", "batchnorm", "norm_type"),
        ("position_encoding", "absolute", "position_encoding"),
        ("mlp_type", "relu", "mlp_type"),
        ("norm_epsilon", 0.0, "norm_epsilon"),
        ("rope_base", 1.0, "rope_base"),
        ("n_kv_heads", 3, "n_kv_heads"),
    ],
)
def test_modern_invalid_configurations_fail_before_forward(
    field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TinyGPT(_modern_config(**{field: value}))


def test_modern_forward_is_causal_and_loss_interface_is_unchanged() -> None:
    torch.manual_seed(41)
    model = TinyGPT(_modern_config()).eval()
    first = torch.tensor([[1, 2, 3, 4, 5, 6]])
    second = torch.tensor([[1, 2, 3, 4, 7, 8]])
    first_logits = model(first)
    second_logits = model(second)
    torch.testing.assert_close(first_logits[:, :4], second_logits[:, :4])
    loss = language_model_loss(first_logits, torch.zeros_like(first))
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_modern_model_can_overfit_one_fixed_batch() -> None:
    torch.manual_seed(42)
    model = TinyGPT(_modern_config(vocab_size=8, context_length=4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.04, weight_decay=0.0)
    inputs = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    targets = torch.tensor([[1, 2, 3, 0], [5, 6, 7, 4]])
    initial = float(language_model_loss(model(inputs), targets).detach())
    loss = torch.tensor(initial)
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        loss = language_model_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < initial * 0.1


def test_parameter_report_deduplicates_tied_weights_and_tracks_components() -> None:
    config = _modern_config(vocab_size=20, tie_embeddings=True)
    tied = TinyGPT(config)
    report = parameter_report(tied)
    assert report["total"] == sum(parameter.numel() for parameter in tied.parameters())
    assert report["total"] == report["trainable"]
    assert not any("position_embedding" in name for name, _ in tied.named_parameters())

    untied = TinyGPT(ModelConfig(**{**config.__dict__, "tie_embeddings": False}))
    assert parameter_report(untied)["total"] == report["total"] + 20 * 16


def test_exact_parameter_formula_covers_all_component_combinations() -> None:
    for (
        norm_type,
        position_encoding,
        mlp_type,
        n_kv_heads,
        bias,
        tied,
    ) in itertools.product(
        ("layernorm", "rmsnorm"),
        ("learned", "rope"),
        ("gelu", "swiglu"),
        (1, 2, 4),
        (False, True),
        (False, True),
    ):
        config = _modern_config(
            norm_type=norm_type,
            position_encoding=position_encoding,
            mlp_type=mlp_type,
            n_kv_heads=n_kv_heads,
            bias=bias,
            tie_embeddings=tied,
        )
        assert parameter_report(TinyGPT(config))["total"] == _expected_parameters(
            config
        )


def test_modern_checkpoint_round_trip_preserves_logits(tmp_path: Path) -> None:
    tokenizer = CharTokenizer()
    tokenizer.train("abcdefgh")
    config = _modern_config(vocab_size=tokenizer.vocab_size)
    torch.manual_seed(43)
    model = TinyGPT(config).eval()
    optimizer = torch.optim.AdamW(model.parameters())
    inputs = torch.tensor([[1, 2, 3, 4]])
    expected = model(inputs, position_offset=19).detach()
    path = tmp_path / "modern.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        step=1,
        tokens_seen=32,
        config={"model": asdict(config)},
        tokenizer=tokenizer,
        tokenizer_path=None,
        data_fingerprint="data",
        resume_signature_value="signature",
        resume_environment_value=resume_environment(
            torch.device("cpu"), next(model.parameters()).dtype
        ),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=1.0,
    )
    restored = TinyGPT(config).eval()
    restored.load_state_dict(load_checkpoint(path)["model_state"], strict=True)
    torch.testing.assert_close(restored(inputs, position_offset=19), expected)


def test_classic_state_dict_names_and_default_config_remain_compatible() -> None:
    legacy_payload = {
        "type": "gpt",
        "vocab_size": 20,
        "context_length": 8,
        "n_layers": 1,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 32,
        "dropout": 0.0,
        "bias": True,
        "tie_embeddings": True,
    }
    config = ModelConfig.from_dict(legacy_payload)
    assert config.norm_type == "layernorm"
    assert config.position_encoding == "learned"
    assert config.mlp_type == "gelu"
    assert config.n_kv_heads == config.n_heads
    model = TinyGPT(config)
    names = set(model.state_dict())
    assert "position_embedding.weight" in names
    assert "blocks.0.attention.qkv_projection.weight" in names
    assert "blocks.0.mlp.up_projection.weight" in names
    restored = TinyGPT(ModelConfig.from_dict(legacy_payload))
    restored.load_state_dict(model.state_dict(), strict=True)


def test_tinygpt_rejects_invalid_inputs_and_learned_position_states() -> None:
    with pytest.raises(ValueError, match="requires model.type"):
        TinyGPT(ModelConfig(type="bigram", vocab_size=8))
    config = _modern_config(position_encoding="learned", n_kv_heads=4, n_layers=2)
    model = TinyGPT(config).eval()
    with pytest.raises(ValueError, match="shape"):
        model(torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="positive"):
        model(torch.empty((1, 0), dtype=torch.long))
    with pytest.raises(ValueError, match="context"):
        model(torch.ones((1, 2), dtype=torch.long), position_offset=7)

    _, cache = model(torch.tensor([[1, 2, 3]]), use_cache=True)
    with pytest.raises(ValueError, match="position_offset"):
        model(
            torch.tensor([[4]]),
            position_offset=4,
            past_key_values=cache,
            use_cache=True,
        )
    wrong_batch = tuple(
        (keys.expand(2, -1, -1, -1), values.expand(2, -1, -1, -1))
        for keys, values in cache
    )
    with pytest.raises(ValueError, match="batch size"):
        model(torch.tensor([[4]]), past_key_values=wrong_batch, use_cache=True)
    unequal_lengths = tuple(cache)
    unequal_lengths = (
        unequal_lengths[0],
        (
            unequal_lengths[1][0][:, :, :-1],
            unequal_lengths[1][1][:, :, :-1],
        ),
    )
    with pytest.raises(ValueError, match="same sequence length"):
        model(torch.tensor([[4]]), past_key_values=unequal_lengths, use_cache=True)
