from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

import tinyllm.compare as compare_module
from tinyllm.checkpoint import resume_environment, resume_signature, save_checkpoint
from tinyllm.compare import (
    build_comparison_report,
    parse_run_specifications,
    render_markdown,
    write_comparison_report,
)
from tinyllm.config import ExperimentConfig
from tinyllm.experiment import canonical_sha256, checkpoint_run_record
from tinyllm.model import architecture_report, build_model, parameter_report
from tinyllm.tokenizer.char import CharTokenizer
from tinyllm.train import train_experiment


def _checkpoint(
    root: Path,
    name: str,
    *,
    modern: bool,
    tokens_seen: int = 64,
    data_fingerprint: str = "same-data",
) -> Path:
    tokenizer = CharTokenizer()
    tokenizer.train("abcdef模型训练")
    model_payload: dict[str, Any] = {
        "type": "gpt",
        "vocab_size": tokenizer.vocab_size,
        "context_length": 4,
        "n_layers": 1,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 24 if modern else 32,
        "dropout": 0.0,
        "bias": not modern,
    }
    if modern:
        model_payload.update(
            n_kv_heads=2,
            norm_type="rmsnorm",
            position_encoding="rope",
            mlp_type="swiglu",
        )
    payload = {
        "name": name,
        "seed": 7,
        "data": {"train_files": [str(root / "corpus.txt")]},
        "tokenizer": {"type": "char", "path": str(root / "tokenizer.json")},
        "model": model_payload,
        "training": {
            "batch_size": 2,
            "max_steps": 2,
            "eval_interval": 1,
            "eval_batches": 1,
            "log_interval": 1,
            "checkpoint_interval": 1,
            "checkpoint_dir": str(root / name),
            "log_path": str(root / f"{name}.jsonl"),
            "device": "cpu",
        },
    }
    config = ExperimentConfig.from_dict(payload)
    effective = config.to_dict()
    model = build_model(config.model)
    optimizer = torch.optim.AdamW(model.parameters())
    path = root / f"{name}.pt"
    architecture = architecture_report(model)
    parameters = parameter_report(model)
    metrics = {
        "train_loss": 2.0 if modern else 2.2,
        "train_perplexity": 7.4,
        "validation_loss": 2.1 if modern else 2.3,
        "validation_perplexity": 8.2,
        "training_tokens_per_second": 1000.0 if modern else 900.0,
        "peak_device_memory_bytes": None,
        "wall_clock_seconds": 1.5,
        "tokens_seen": tokens_seen,
    }
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        step=2,
        tokens_seen=tokens_seen,
        config=effective,
        tokenizer=tokenizer,
        tokenizer_path=None,
        data_fingerprint=data_fingerprint,
        resume_signature_value=resume_signature(effective),
        resume_environment_value=resume_environment(
            torch.device("cpu"), next(model.parameters()).dtype
        ),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=metrics["validation_loss"],
        extra_state={
            "experiment_metrics": metrics,
            "parameters": parameters,
            "architecture": architecture,
            "config_sha256": canonical_sha256(effective),
            "python_version": sys.version.split()[0],
        },
    )
    return path


def test_compare_report_schema_metrics_and_markdown(tmp_path: Path) -> None:
    classic = _checkpoint(tmp_path, "classic", modern=False)
    modern = _checkpoint(tmp_path, "modern", modern=True)
    report = build_comparison_report(
        [("classic", classic), ("modern", modern)],
        device_name="cpu",
        prompt=None,
        max_new_tokens=6,
    )
    assert report["format_version"] == 1
    assert report["comparability"] == {"comparable": True, "reasons": []}
    assert len(report["runs"]) == 2
    assert report["metric_deltas"][0]["metrics"]["parameters"]["baseline"] > 0
    modern_run = report["runs"][1]
    assert modern_run["architecture"]["position_encoding"] == "rope"
    assert modern_run["generation"]["cache_evictions"] > 0
    assert modern_run["generation"]["peak_kv_cache_bytes_per_layer"]
    assert "statistically limited" in report["warnings"][0]
    markdown = render_markdown(report)
    assert "| modern |" in markdown

    json_path = tmp_path / "comparison" / "result.json"
    markdown_path = tmp_path / "comparison" / "result.md"
    write_comparison_report(report, json_path, markdown_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["format_version"] == 1
    assert markdown_path.read_text(encoding="utf-8") == markdown


def test_compare_marks_identity_differences_as_not_comparable(tmp_path: Path) -> None:
    first = _checkpoint(tmp_path, "first", modern=False)
    second = _checkpoint(
        tmp_path,
        "second",
        modern=True,
        tokens_seen=96,
        data_fingerprint="different-data",
    )
    report = build_comparison_report(
        [("first", first), ("second", second)],
        prompt="a",
        max_new_tokens=2,
    )
    assert report["comparability"]["comparable"] is False
    reasons = " ".join(report["comparability"]["reasons"])
    assert "data fingerprint" in reasons
    assert "training token budget" in reasons
    assert "Comparability reasons" in render_markdown(report)


def test_compare_rejects_bad_run_specs_and_insufficient_metrics(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="At least two"):
        parse_run_specifications(["only=model.pt"])
    with pytest.raises(ValueError, match="Duplicate"):
        parse_run_specifications(["same=a.pt", "same=b.pt"])
    with pytest.raises(ValueError, match="NAME=PATH"):
        parse_run_specifications(["broken", "valid=a.pt"])
    with pytest.raises(ValueError, match="NAME=PATH"):
        parse_run_specifications(["=empty.pt", "valid=a.pt"])
    assert parse_run_specifications(["first=a.pt", "second=b.pt"]) == [
        ("first", Path("a.pt")),
        ("second", Path("b.pt")),
    ]
    with pytest.raises(ValueError, match="At least two runs"):
        build_comparison_report([])
    with pytest.raises(ValueError, match="unique"):
        build_comparison_report(
            [("duplicate", Path("a.pt")), ("duplicate", Path("b.pt"))]
        )

    checkpoint = _checkpoint(tmp_path, "missing", modern=False)
    payload = torch.load(checkpoint, weights_only=False)
    payload["extra_state"].pop("experiment_metrics")
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="insufficient metrics"):
        checkpoint_run_record("missing", checkpoint)

    invalid = _checkpoint(tmp_path, "invalid", modern=False)
    invalid_payload = torch.load(invalid, weights_only=False)
    invalid_payload["extra_state"]["experiment_metrics"]["train_loss"] = float("nan")
    torch.save(invalid_payload, invalid)
    with pytest.raises(ValueError, match="invalid metrics"):
        checkpoint_run_record("invalid", invalid)


def test_checkpoint_record_can_fall_back_to_jsonl_metrics(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path, "fallback", modern=True)
    payload = torch.load(checkpoint, weights_only=False)
    payload["extra_state"] = {}
    torch.save(payload, checkpoint)
    log_path = tmp_path / "fallback.jsonl"
    events = [
        {"event": "run_start"},
        {
            "event": "train",
            "loss": 2.0,
            "perplexity": 7.0,
            "tokens_per_second": 99.0,
            "device_memory_bytes": 12,
        },
        {"event": "validation", "loss": 2.1, "perplexity": 8.0},
        {"event": "run_end", "tokens_seen": 64, "wall_clock_seconds": 1.2},
    ]
    log_path.write_text(
        "\n" + "\n".join(json.dumps(event) for event in events) + "\n[]\n",
        encoding="utf-8",
    )
    record = checkpoint_run_record("fallback", checkpoint)
    assert record["metrics"]["training_tokens_per_second"] == 99.0
    assert record["metrics"]["peak_device_memory_bytes"] == 12
    assert record["parameters"]["total"] > 0
    assert record["architecture"]["position_encoding"] == "rope"

    log_path.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL"):
        checkpoint_run_record("fallback", checkpoint)


def test_compare_argument_edges_and_main_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classic = _checkpoint(tmp_path, "edge-classic", modern=False)
    modern = _checkpoint(tmp_path, "edge-modern", modern=True)
    with pytest.raises(ValueError, match="positive"):
        build_comparison_report(
            [("classic", classic), ("modern", modern)], max_new_tokens=0
        )

    output = tmp_path / "main.json"
    markdown = tmp_path / "main.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tinyllm-compare",
            "--run",
            f"classic={classic}",
            "--run",
            f"modern={modern}",
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--prompt",
            "a",
            "--max-new-tokens",
            "2",
        ],
    )
    compare_module.main()
    assert output.exists() and markdown.exists()


def _write_cli_config(
    root: Path, *, name: str, modern: bool, corpus: Path, tokenizer: Path
) -> Path:
    model: dict[str, Any] = {
        "type": "gpt",
        "context_length": 4,
        "n_layers": 1,
        "d_model": 16,
        "n_heads": 4,
        "d_ff": 24 if modern else 32,
        "dropout": 0.0,
        "bias": not modern,
    }
    if modern:
        model.update(
            n_kv_heads=2,
            norm_type="rmsnorm",
            position_encoding="rope",
            mlp_type="swiglu",
        )
    payload = {
        "name": name,
        "seed": 77,
        "data": {
            "train_files": [str(corpus)],
            "validation_fraction": 0.2,
            "cache_dir": str(root / "token-cache"),
        },
        "tokenizer": {"type": "char", "path": str(tokenizer)},
        "model": model,
        "training": {
            "batch_size": 2,
            "max_steps": 2,
            "learning_rate": 0.02,
            "weight_decay": 0.0,
            "eval_interval": 1,
            "eval_batches": 1,
            "log_interval": 1,
            "checkpoint_interval": 1,
            "checkpoint_dir": str(root / f"checkpoints-{name}"),
            "log_path": str(root / f"{name}.jsonl"),
            "device": "cpu",
        },
    }
    path = root / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def _run_module(module: str, *arguments: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *(str(argument) for argument in arguments)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_modern_train_evaluate_generate_compare_cli_chain(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdef 模型训练。\n" * 80, encoding="utf-8")
    tokenizer = tmp_path / "tokenizer.json"
    classic_config = _write_cli_config(
        tmp_path,
        name="classic",
        modern=False,
        corpus=corpus,
        tokenizer=tokenizer,
    )
    modern_config = _write_cli_config(
        tmp_path,
        name="modern",
        modern=True,
        corpus=corpus,
        tokenizer=tokenizer,
    )
    _run_module("tinyllm.tokenizer.train", "--config", classic_config)
    _run_module("tinyllm.train", "--config", classic_config)
    _run_module("tinyllm.train", "--config", modern_config)
    classic_checkpoint = tmp_path / "checkpoints-classic" / "latest.pt"
    modern_checkpoint = tmp_path / "checkpoints-modern" / "latest.pt"

    evaluation = _run_module(
        "tinyllm.evaluate",
        "--checkpoint",
        modern_checkpoint,
        "--device",
        "cpu",
        "--max-batches",
        1,
    )
    assert json.loads(evaluation.stdout)["validation_loss"] > 0
    generation = _run_module(
        "tinyllm.generate",
        "--checkpoint",
        modern_checkpoint,
        "--prompt",
        "a",
        "--max-new-tokens",
        6,
        "--greedy",
        "--device",
        "cpu",
        "--json",
    )
    generation_payload = json.loads(generation.stdout)
    assert generation_payload["position_encoding"] == "rope"

    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    _run_module(
        "tinyllm.compare",
        "--run",
        f"classic={classic_checkpoint}",
        "--run",
        f"modern={modern_checkpoint}",
        "--output",
        output,
        "--markdown",
        markdown,
        "--prompt",
        "a",
        "--max-new-tokens",
        6,
        "--device",
        "cpu",
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["comparability"]["comparable"] is True
    assert markdown.exists()

    changed_payload = yaml.safe_load(modern_config.read_text(encoding="utf-8"))
    changed_payload["model"]["rope_base"] = 20000.0
    changed_config = tmp_path / "modern-changed.yaml"
    changed_config.write_text(
        yaml.safe_dump(changed_payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="model configuration"):
        train_experiment(changed_config, resume=modern_checkpoint)
