from __future__ import annotations

import pytest
import torch

from tinyllm.generate import filter_logits, sample_next_token


def test_greedy_selects_highest_logit() -> None:
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    result = sample_next_token(logits, greedy=True)
    assert result.tolist() == [[1]]


def test_top_k_keeps_only_k_candidates() -> None:
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    filtered = filter_logits(logits, top_k=2)
    assert torch.isfinite(filtered).sum().item() == 2
    assert torch.isfinite(filtered[0, 1])
    assert torch.isfinite(filtered[0, 2])

    tied = filter_logits(torch.ones((1, 4)), top_k=2)
    assert torch.isfinite(tied).sum().item() == 2


def test_top_p_keeps_minimum_nucleus() -> None:
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    filtered = filter_logits(logits, top_p=0.75)
    assert torch.isfinite(filtered).sum().item() == 2
    assert torch.isfinite(filtered[0, 0])
    assert torch.isfinite(filtered[0, 1])


def test_seeded_sampling_is_reproducible() -> None:
    logits = torch.zeros((1, 10))
    first = torch.Generator().manual_seed(99)
    second = torch.Generator().manual_seed(99)
    assert torch.equal(
        sample_next_token(logits, generator=first),
        sample_next_token(logits, generator=second),
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"temperature": 0.0}, "temperature"),
        ({"top_k": 0}, "top_k"),
        ({"top_p": 0.0}, "top_p"),
    ],
)
def test_invalid_sampling_parameters_are_rejected(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        filter_logits(torch.zeros((1, 4)), **kwargs)
