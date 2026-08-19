from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tinyllm.checkpoint import (
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint_tokenizer,
)
from tinyllm.model import BigramLanguageModel
from tinyllm.tokenizer.char import CharTokenizer


def test_checkpoint_round_trip_preserves_logits_and_metadata(
    tmp_path: Path, char_tokenizer: CharTokenizer
) -> None:
    torch.manual_seed(5)
    model = BigramLanguageModel(char_tokenizer.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    inputs = torch.tensor([[0, 1, 2]])
    expected = model(inputs).detach().clone()
    checkpoint_path = tmp_path / "model.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=7,
        tokens_seen=84,
        config={"model": {"type": "bigram"}},
        tokenizer=char_tokenizer,
        tokenizer_path=None,
        data_fingerprint="data-123",
        resume_signature_value="resume-123",
        best_validation_loss=1.25,
        extra_state={"marker": "saved"},
    )

    checkpoint = load_checkpoint(checkpoint_path)
    restored = BigramLanguageModel(char_tokenizer.vocab_size)
    restored.load_state_dict(checkpoint["model_state"])
    torch.testing.assert_close(restored(inputs), expected)
    assert checkpoint["step"] == 7
    assert checkpoint["tokens_seen"] == 84
    assert checkpoint["best_validation_loss"] == 1.25
    assert checkpoint["data_fingerprint"] == "data-123"
    assert checkpoint["resume_signature"] == "resume-123"
    assert checkpoint["extra_state"]["marker"] == "saved"
    validate_checkpoint_tokenizer(checkpoint, char_tokenizer)


def test_checkpoint_rejects_different_tokenizer(
    tmp_path: Path, char_tokenizer: CharTokenizer
) -> None:
    model = BigramLanguageModel(char_tokenizer.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters())
    checkpoint_path = tmp_path / "model.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=0,
        tokens_seen=0,
        config={},
        tokenizer=char_tokenizer,
        tokenizer_path=None,
        data_fingerprint="data-123",
        resume_signature_value="resume-123",
        best_validation_loss=None,
    )
    other = CharTokenizer()
    other.train("completely different vocabulary")
    with pytest.raises(ValueError, match="does not match"):
        validate_checkpoint_tokenizer(load_checkpoint(checkpoint_path), other)
