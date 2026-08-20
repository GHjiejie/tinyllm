from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tinyllm.checkpoint import (
    load_checkpoint,
    resume_environment,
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
    save_arguments = {
        "model": model,
        "optimizer": optimizer,
        "step": 7,
        "tokens_seen": 84,
        "config": {"model": {"type": "bigram"}},
        "tokenizer": char_tokenizer,
        "tokenizer_path": None,
        "data_fingerprint": "data-123",
        "resume_signature_value": "resume-123",
        "resume_environment_value": resume_environment(
            torch.device("cpu"), next(model.parameters()).dtype
        ),
        "train_batcher_rng_state": torch.Generator().get_state(),
        "best_validation_loss": 1.25,
        "extra_state": {"marker": "saved"},
    }
    save_checkpoint(checkpoint_path, **save_arguments)

    checkpoint = load_checkpoint(checkpoint_path)
    restored = BigramLanguageModel(char_tokenizer.vocab_size)
    restored.load_state_dict(checkpoint["model_state"])
    torch.testing.assert_close(restored(inputs), expected)
    assert checkpoint["step"] == 7
    assert checkpoint["tokens_seen"] == 84
    assert checkpoint["best_validation_loss"] == 1.25
    assert checkpoint["data_fingerprint"] == "data-123"
    assert checkpoint["resume_signature"] == "resume-123"
    assert checkpoint["resume_environment"]["resolved_device_type"] == "cpu"
    assert checkpoint["train_batcher_rng_state"].dtype == torch.uint8
    assert checkpoint["extra_state"]["marker"] == "saved"
    validate_checkpoint_tokenizer(checkpoint, char_tokenizer)

    with pytest.raises(ValueError, match="Resume environment is missing"):
        save_checkpoint(
            tmp_path / "missing-environment.pt",
            **(save_arguments | {"resume_environment_value": {}}),
        )
    with pytest.raises(ValueError, match="RNG state"):
        save_checkpoint(
            tmp_path / "invalid-rng.pt",
            **(
                save_arguments
                | {"train_batcher_rng_state": torch.tensor([1], dtype=torch.uint8)}
            ),
        )


def test_checkpoint_loader_rejects_invalid_payloads(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(tmp_path / "missing.pt")

    invalid_mapping = tmp_path / "invalid-mapping.pt"
    torch.save([], invalid_mapping)
    with pytest.raises(ValueError, match="mapping"):
        load_checkpoint(invalid_mapping)

    base = {
        "format_version": 2,
        "model_state": {},
        "optimizer_state": {},
        "step": 0,
        "tokens_seen": 0,
        "config": {},
        "tokenizer": {},
        "tokenizer_fingerprint": "tokenizer",
        "best_validation_loss": None,
        "python_random_state": None,
        "torch_random_state": torch.get_rng_state(),
        "data_fingerprint": "data",
        "resume_signature": "resume",
    }
    invalid_format = tmp_path / "invalid-format.pt"
    torch.save(base | {"format_version": 99}, invalid_format)
    with pytest.raises(ValueError, match="Unsupported"):
        load_checkpoint(invalid_format)

    missing_base = tmp_path / "missing-base.pt"
    torch.save(
        {key: value for key, value in base.items() if key != "model_state"},
        missing_base,
    )
    with pytest.raises(ValueError, match="model_state"):
        load_checkpoint(missing_base)

    missing_v2 = tmp_path / "missing-v2.pt"
    torch.save(
        {key: value for key, value in base.items() if key != "data_fingerprint"},
        missing_v2,
    )
    with pytest.raises(ValueError, match="data_fingerprint"):
        load_checkpoint(missing_v2)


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
        resume_environment_value=resume_environment(
            torch.device("cpu"), next(model.parameters()).dtype
        ),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=None,
    )
    other = CharTokenizer()
    other.train("completely different vocabulary")
    with pytest.raises(ValueError, match="does not match"):
        validate_checkpoint_tokenizer(load_checkpoint(checkpoint_path), other)
