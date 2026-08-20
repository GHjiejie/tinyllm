from __future__ import annotations

import pytest
import torch

from tinyllm.config import ModelConfig
from tinyllm.model import TinyGPT
from tinyllm.model.gpt import PastKeyValues
from tinyllm.model.position import RotaryEmbedding, apply_rotary_embedding


def _rope_config(**changes: object) -> ModelConfig:
    values: dict[str, object] = {
        "type": "gpt",
        "vocab_size": 32,
        "context_length": 12,
        "n_layers": 2,
        "d_model": 32,
        "n_heads": 4,
        "d_ff": 48,
        "dropout": 0.0,
        "position_encoding": "rope",
    }
    values.update(changes)
    return ModelConfig(**values)


def test_rope_position_zero_is_identity_and_norm_is_preserved() -> None:
    torch.manual_seed(20)
    rotary = RotaryEmbedding(8)
    values = torch.randn(2, 3, 4, 8)
    positions = torch.tensor([0, 1, 7, 19])
    rotated = rotary(values, positions)
    torch.testing.assert_close(rotated[:, :, 0], values[:, :, 0])

    before = values.float().reshape(2, 3, 4, 4, 2).norm(dim=-1)
    after = rotated.float().reshape(2, 3, 4, 4, 2).norm(dim=-1)
    torch.testing.assert_close(after, before, atol=1.0e-5, rtol=1.0e-5)
    half_precision = rotary(values.half(), positions)
    assert half_precision.dtype == torch.float16


def test_rope_segmented_cached_forward_matches_full_global_positions() -> None:
    torch.manual_seed(21)
    model = TinyGPT(_rope_config()).eval()
    token_ids = torch.randint(0, 32, (1, 9))
    full = model(token_ids, position_offset=37)

    prefix_logits, cache = model(token_ids[:, :4], position_offset=37, use_cache=True)
    torch.testing.assert_close(prefix_logits, full[:, :4], atol=1.0e-5, rtol=1.0e-5)
    for index in range(4, token_ids.size(1)):
        logits, cache = model(
            token_ids[:, index : index + 1],
            position_offset=37 + index,
            past_key_values=cache,
            use_cache=True,
        )
        torch.testing.assert_close(
            logits[:, -1], full[:, index], atol=1.0e-5, rtol=1.0e-5
        )


def test_rope_removes_learned_positions_and_cache_state_is_not_persistent() -> None:
    model = TinyGPT(_rope_config())
    assert not hasattr(model, "position_embedding")
    assert not any("inverse_frequency" in name for name in model.state_dict())
    assert not any("position_embedding" in name for name in model.state_dict())

    restored = TinyGPT(_rope_config())
    restored.load_state_dict(model.state_dict(), strict=True)
    inputs = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(
        restored(inputs, position_offset=99), model(inputs, position_offset=99)
    )


def test_rope_configuration_and_positions_are_validated() -> None:
    with pytest.raises(ValueError, match="positive and even"):
        RotaryEmbedding(3)
    with pytest.raises(ValueError, match="base"):
        RotaryEmbedding(8, base=1.0)
    with pytest.raises(ValueError, match="even"):
        TinyGPT(_rope_config(d_model=20, n_heads=4))
    rotary = RotaryEmbedding(8)
    with pytest.raises(ValueError, match="one-dimensional"):
        rotary.frequencies(
            torch.zeros(1, 1, dtype=torch.long), device=torch.device("cpu")
        )
    with pytest.raises(ValueError, match="empty"):
        rotary.frequencies(
            torch.tensor([], dtype=torch.long), device=torch.device("cpu")
        )
    with pytest.raises(ValueError, match="integer"):
        rotary.frequencies(torch.tensor([0.0]), device=torch.device("cpu"))
    with pytest.raises(ValueError, match="negative"):
        rotary(torch.zeros(1, 1, 1, 8), torch.tensor([-1]))
    with pytest.raises(ValueError, match="shape"):
        apply_rotary_embedding(torch.zeros(1, 8), torch.zeros(1, 4), torch.zeros(1, 4))
    with pytest.raises(ValueError, match="even"):
        apply_rotary_embedding(
            torch.zeros(1, 1, 1, 7), torch.zeros(1, 3), torch.zeros(1, 3)
        )
    with pytest.raises(ValueError, match="share shape"):
        apply_rotary_embedding(
            torch.zeros(1, 1, 1, 8), torch.zeros(1, 4), torch.zeros(1, 3)
        )
    with pytest.raises(ValueError, match="match input"):
        apply_rotary_embedding(
            torch.zeros(1, 1, 2, 8), torch.zeros(1, 4), torch.zeros(1, 4)
        )
    model = TinyGPT(_rope_config()).eval()
    _, cache = model(torch.tensor([[1, 2, 3]]), position_offset=10, use_cache=True)
    with pytest.raises(ValueError, match="explicit"):
        model(torch.tensor([[4]]), past_key_values=cache, use_cache=True)
    with pytest.raises(ValueError, match="incompatible"):
        model(
            torch.tensor([[4]]),
            position_offset=2,
            past_key_values=tuple(cache),
            use_cache=True,
        )
    with pytest.raises(ValueError, match="next position"):
        model(
            torch.tensor([[4]]),
            position_offset=4,
            past_key_values=cache,
            use_cache=True,
        )
    wrong_encoding = PastKeyValues(
        tuple(cache), next_position=13, position_encoding="learned"
    )
    with pytest.raises(ValueError, match="position encoding"):
        model(
            torch.tensor([[4]]),
            position_offset=13,
            past_key_values=wrong_encoding,
            use_cache=True,
        )
    invalid_position = PastKeyValues(
        tuple(cache), next_position=2, position_encoding="rope"
    )
    with pytest.raises(ValueError, match="incompatible with its length"):
        model(
            torch.tensor([[4]]),
            position_offset=2,
            past_key_values=invalid_position,
            use_cache=True,
        )
