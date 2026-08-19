from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tinyllm.checkpoint import load_checkpoint
from tinyllm.tokenizer.train import train_tokenizer
from tinyllm.train import train_experiment


def _write_resume_config(
    root: Path,
    *,
    run_name: str,
    learning_rate: float = 0.01,
) -> Path:
    corpus = root / "corpus.txt"
    if not corpus.exists():
        corpus.write_text("abcd efgh。模型训练。\n" * 100, encoding="utf-8")
    payload = {
        "name": run_name,
        "seed": 123,
        "data": {
            "train_files": [str(corpus)],
            "validation_fraction": 0.2,
            "cache_enabled": True,
            "cache_dir": str(root / "token-cache"),
        },
        "tokenizer": {
            "type": "char",
            "path": str(root / "tokenizer.json"),
        },
        "model": {
            "type": "gpt",
            "context_length": 4,
            "n_layers": 1,
            "d_model": 16,
            "n_heads": 4,
            "d_ff": 32,
            "dropout": 0.2,
        },
        "training": {
            "batch_size": 4,
            "max_steps": 6,
            "learning_rate": learning_rate,
            "min_learning_rate": 0.001,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "lr_schedule": "cosine",
            "warmup_steps": 1,
            "eval_interval": 100,
            "eval_batches": 2,
            "log_interval": 100,
            "checkpoint_interval": 100,
            "checkpoint_dir": str(root / f"checkpoints-{run_name}"),
            "log_path": str(root / f"{run_name}.jsonl"),
            "device": "cpu",
        },
    }
    config_path = root / f"{run_name}.yaml"
    config_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def _assert_nested_equal(left: Any, right: Any) -> None:
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_nested_equal(left_item, right_item)
    else:
        assert left == right


def test_interrupted_training_exactly_matches_continuous_training(
    tmp_path: Path,
) -> None:
    full_config = _write_resume_config(tmp_path, run_name="full")
    split_config = _write_resume_config(tmp_path, run_name="split")
    train_tokenizer(full_config)

    full_path = train_experiment(full_config)
    interrupted_path = train_experiment(split_config, stop_after_step=3)
    resumed_path = train_experiment(split_config, resume=interrupted_path)

    full = load_checkpoint(full_path)
    resumed = load_checkpoint(resumed_path)
    assert full["step"] == resumed["step"] == 6
    assert full["tokens_seen"] == resumed["tokens_seen"]
    assert full["data_fingerprint"] == resumed["data_fingerprint"]
    assert full["resume_signature"] == resumed["resume_signature"]
    _assert_nested_equal(full["model_state"], resumed["model_state"])
    _assert_nested_equal(full["optimizer_state"], resumed["optimizer_state"])
    _assert_nested_equal(
        full["extra_state"]["train_batcher_rng_state"],
        resumed["extra_state"]["train_batcher_rng_state"],
    )


def test_strict_resume_rejects_config_and_data_drift(tmp_path: Path) -> None:
    config = _write_resume_config(tmp_path, run_name="strict")
    train_tokenizer(config)
    checkpoint_path = train_experiment(config, stop_after_step=2)

    changed_config = _write_resume_config(
        tmp_path,
        run_name="changed-lr",
        learning_rate=0.02,
    )
    with pytest.raises(ValueError, match="resume signature"):
        train_experiment(changed_config, resume=checkpoint_path)

    # An explicit non-exact resume accepts trajectory changes while retaining
    # model, tokenizer, and data identity checks.
    train_experiment(
        changed_config,
        resume=checkpoint_path,
        allow_non_exact_resume=True,
        stop_after_step=3,
    )

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(corpus.read_text(encoding="utf-8") + "a", encoding="utf-8")
    with pytest.raises(ValueError, match="data fingerprint"):
        train_experiment(
            changed_config,
            resume=checkpoint_path,
            allow_non_exact_resume=True,
        )


def test_legacy_checkpoint_requires_explicit_non_exact_resume(tmp_path: Path) -> None:
    config = _write_resume_config(tmp_path, run_name="legacy")
    train_tokenizer(config)
    checkpoint_path = train_experiment(config, stop_after_step=2)
    checkpoint = load_checkpoint(checkpoint_path)
    checkpoint["format_version"] = 1
    checkpoint.pop("data_fingerprint")
    checkpoint.pop("resume_signature")
    checkpoint["config"]["data"].pop("cache_enabled")
    checkpoint["config"]["data"].pop("cache_dir")
    checkpoint["config"]["data"].pop("cache_chunk_chars")
    legacy_path = tmp_path / "legacy-v0.1.pt"
    torch.save(checkpoint, legacy_path)

    with pytest.raises(ValueError, match="Legacy checkpoint cannot be exactly resumed"):
        train_experiment(config, resume=legacy_path, stop_after_step=3)

    resumed_path = train_experiment(
        config,
        resume=legacy_path,
        allow_non_exact_resume=True,
        stop_after_step=3,
    )
    assert load_checkpoint(resumed_path)["step"] == 3
