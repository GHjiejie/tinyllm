from __future__ import annotations

from pathlib import Path

import pytest

from tinyllm.config import ExperimentConfig, ModelConfig, load_experiment_config


def test_load_minimal_config(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        """
name: test
data:
  train_files: [corpus.txt]
tokenizer:
  type: char
model:
  type: bigram
  context_length: 4
training:
  max_steps: 2
""".strip(),
        encoding="utf-8",
    )
    config = load_experiment_config(config_path)
    assert config.name == "test"
    assert config.seed == 1337
    assert config.data.train_files == ("corpus.txt",)
    assert config.data.cache_chunk_chars == 1_048_576
    assert config.model.type == "bigram"


def test_unknown_config_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown keys in model"):
        ExperimentConfig.from_dict(
            {
                "data": {"train_files": ["corpus.txt"]},
                "model": {"typo": 123},
            }
        )


def test_model_requires_divisible_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig.from_dict({"type": "gpt", "d_model": 30, "n_heads": 4})


def test_model_vocab_must_match_tokenizer() -> None:
    config = ModelConfig(type="bigram", vocab_size=10)
    with pytest.raises(ValueError, match="does not match"):
        config.with_vocab_size(11)


def test_cache_chunk_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="cache_chunk_chars must be positive"):
        ExperimentConfig.from_dict(
            {
                "data": {
                    "train_files": ["corpus.txt"],
                    "cache_chunk_chars": 0,
                }
            }
        )
