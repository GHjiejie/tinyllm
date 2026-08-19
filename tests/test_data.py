from __future__ import annotations

import pytest
import torch

from tinyllm.data import TokenBatcher, encode_documents, split_documents


def test_split_happens_on_raw_documents() -> None:
    training, validation = split_documents(["one", "two", "three"], 0.34)
    assert training == ["one", "two"]
    assert validation == ["three"]

    training, validation = split_documents(["abcdefghij"], 0.2)
    assert training == ["abcdefgh"]
    assert validation == ["ij"]


def test_multiple_documents_require_eos(char_tokenizer) -> None:
    with pytest.raises(ValueError, match="EOS"):
        encode_documents(
            ["天地", "宇宙"],
            char_tokenizer,
            add_eos_between_documents=False,
        )
    encoded = encode_documents(
        ["天地", "宇宙"], char_tokenizer, add_eos_between_documents=True
    )
    assert encoded.count(char_tokenizer.eos_id) == 2


def test_batch_shift_and_seeded_sampling() -> None:
    tokens = list(range(20))
    first = TokenBatcher(tokens, context_length=5, seed=7)
    second = TokenBatcher(tokens, context_length=5, seed=7)
    x, y = first.sample(4)
    x_again, y_again = second.sample(4)
    assert x.shape == y.shape == (4, 5)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(x, x_again)
    assert torch.equal(y, y_again)


def test_batch_rng_state_can_be_restored() -> None:
    batcher = TokenBatcher(list(range(30)), context_length=4, seed=9)
    state = batcher.rng_state()
    expected = batcher.sample(3)
    batcher.sample(3)
    batcher.set_rng_state(state)
    actual = batcher.sample(3)
    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])


def test_validation_batches_are_deterministic() -> None:
    batcher = TokenBatcher(list(range(30)), context_length=4, seed=1)
    first = list(batcher.sequential_batches(2, max_batches=2))
    second = list(batcher.sequential_batches(2, max_batches=2))
    assert len(first) == len(second) == 2
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left[0], right[0])
        assert torch.equal(left[1], right[1])
