from __future__ import annotations

import copy
from pathlib import Path

import torch
import yaml

from tinyllm.checkpoint import load_checkpoint
from tinyllm.evaluate import evaluate_checkpoint
from tinyllm.generate import generate_from_checkpoint
from tinyllm.tokenizer.train import train_tokenizer
from tinyllm.train import train_experiment


def _write_config(tmp_path: Path, *, max_steps: int) -> Path:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(("abcd efgh。模型训练。\n" * 80), encoding="utf-8")
    payload = {
        "name": "integration",
        "seed": 42,
        "data": {
            "train_files": [str(corpus)],
            "validation_fraction": 0.2,
            "add_eos_between_documents": True,
            "cache_enabled": True,
            "cache_dir": str(tmp_path / "token-cache"),
        },
        "tokenizer": {
            "type": "char",
            "path": str(tmp_path / "tokenizer.json"),
        },
        "model": {"type": "bigram", "context_length": 4},
        "training": {
            "batch_size": 4,
            "max_steps": max_steps,
            "learning_rate": 0.03,
            "weight_decay": 0.0,
            "gradient_clip": 1.0,
            "eval_interval": 1,
            "eval_batches": 2,
            "log_interval": 1,
            "checkpoint_interval": 1,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "log_path": str(tmp_path / "metrics.jsonl"),
            "device": "cpu",
        },
    }
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def test_train_resume_evaluate_and_generate(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, max_steps=2)
    train_tokenizer(config_path)
    checkpoint_path = train_experiment(config_path)
    assert checkpoint_path.exists()
    assert load_checkpoint(checkpoint_path)["step"] == 2

    config_path = _write_config(tmp_path, max_steps=3)
    resumed_path = train_experiment(
        config_path,
        resume=checkpoint_path,
        allow_non_exact_resume=True,
    )
    checkpoint = load_checkpoint(resumed_path)
    assert checkpoint["step"] == 3
    assert checkpoint["tokens_seen"] == 3 * 4 * 4

    metrics = evaluate_checkpoint(resumed_path, device_name="cpu", max_batches=2)
    assert metrics["validation_loss"] > 0
    assert metrics["validation_tokens"] > 4

    first = generate_from_checkpoint(
        resumed_path,
        "模型",
        device_name="cpu",
        max_new_tokens=8,
        top_k=5,
        top_p=None,
        seed=7,
    )
    second = generate_from_checkpoint(
        resumed_path,
        "模型",
        device_name="cpu",
        max_new_tokens=8,
        top_k=5,
        top_p=None,
        seed=7,
    )
    assert first.token_ids == second.token_ids
    assert first.text.startswith("模型")

    legacy_payload = copy.deepcopy(checkpoint)
    legacy_payload["format_version"] = 1
    legacy_payload.pop("data_fingerprint")
    legacy_payload.pop("resume_signature")
    legacy_payload["config"]["data"].pop("cache_enabled")
    legacy_payload["config"]["data"].pop("cache_dir")
    legacy_payload["config"]["data"].pop("cache_chunk_chars")
    legacy_path = tmp_path / "legacy-v0.1.pt"
    torch.save(legacy_payload, legacy_path)

    legacy_metrics = evaluate_checkpoint(legacy_path, device_name="cpu", max_batches=1)
    legacy_generation = generate_from_checkpoint(
        legacy_path,
        "模型",
        device_name="cpu",
        max_new_tokens=2,
        greedy=True,
    )
    assert legacy_metrics["step"] == 3
    assert len(legacy_generation.new_token_ids) == 2


def test_byte_bpe_replaces_character_tokenizer_without_pipeline_changes(
    tmp_path: Path,
) -> None:
    config_path = _write_config(tmp_path, max_steps=1)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["tokenizer"] = {
        "type": "byte_bpe",
        "path": str(tmp_path / "byte-bpe.json"),
        "vocab_size": 280,
        "min_frequency": 1,
        "pretokenization": "whitespace",
    }
    config_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    train_tokenizer(config_path)
    checkpoint_path = train_experiment(config_path)
    checkpoint = load_checkpoint(checkpoint_path)
    assert checkpoint["tokenizer"]["type"] == "byte_bpe"
    assert checkpoint["step"] == 1
