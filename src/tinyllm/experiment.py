"""Experiment identity and checkpoint metric extraction."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from tinyllm.checkpoint import load_checkpoint
from tinyllm.config import ExperimentConfig
from tinyllm.model import architecture_report, build_model, parameter_report
from tinyllm.tokenizer import tokenizer_from_dict


def canonical_sha256(payload: Any) -> str:
    """Hash a JSON-compatible value using one canonical encoding."""

    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _metrics_from_log(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL metric at {path}:{line_number}") from exc
        if isinstance(event, dict):
            events.append(event)
    latest = {
        name: [event for event in events if event.get("event") == name][-1]
        for name in ("run_start", "train", "validation", "run_end")
        if any(event.get("event") == name for event in events)
    }
    metrics: dict[str, Any] = {}
    if train := latest.get("train"):
        metrics.update(
            train_loss=train.get("loss"),
            train_perplexity=train.get("perplexity"),
            training_tokens_per_second=train.get("tokens_per_second"),
            peak_device_memory_bytes=train.get("peak_device_memory_bytes")
            or train.get("device_memory_bytes"),
        )
    if validation := latest.get("validation"):
        metrics.update(
            validation_loss=validation.get("loss"),
            validation_perplexity=validation.get("perplexity"),
        )
    if end := latest.get("run_end"):
        metrics.update(
            wall_clock_seconds=end.get("wall_clock_seconds"),
            tokens_seen=end.get("tokens_seen"),
        )
    return metrics


def checkpoint_run_record(name: str, checkpoint_path: str | Path) -> dict[str, Any]:
    """Return one portable, normalized run record for comparison reports."""

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = ExperimentConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    effective_config = config.to_dict()
    model_config = config.model.with_vocab_size(tokenizer.vocab_size)

    extra_state = checkpoint.get("extra_state")
    if not isinstance(extra_state, dict):
        extra_state = {}
    metrics = extra_state.get("experiment_metrics")
    if not isinstance(metrics, dict):
        metrics = _metrics_from_log(Path(config.training.log_path))

    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    parameters = extra_state.get("parameters")
    if not isinstance(parameters, dict):
        parameters = parameter_report(model)
    architecture = extra_state.get("architecture")
    if not isinstance(architecture, dict):
        architecture = architecture_report(model)

    required_metrics = {
        "train_loss",
        "validation_loss",
        "validation_perplexity",
        "training_tokens_per_second",
        "wall_clock_seconds",
    }
    missing = sorted(key for key in required_metrics if metrics.get(key) is None)
    if missing:
        raise ValueError(f"Run {name!r} has insufficient metrics: {', '.join(missing)}")
    invalid = sorted(
        key
        for key in required_metrics
        if isinstance(metrics[key], bool)
        or not isinstance(metrics[key], (int, float))
        or not math.isfinite(float(metrics[key]))
    )
    if invalid:
        raise ValueError(f"Run {name!r} has invalid metrics: {', '.join(invalid)}")

    return {
        "name": name,
        "checkpoint": str(checkpoint_path),
        "config": effective_config,
        "config_sha256": canonical_sha256(effective_config),
        "data_fingerprint": checkpoint.get("data_fingerprint"),
        "tokenizer_fingerprint": checkpoint.get("tokenizer_fingerprint"),
        "step": int(checkpoint["step"]),
        "tokens_seen": int(checkpoint["tokens_seen"]),
        "seed": config.seed,
        "git_revision": checkpoint.get("git_revision"),
        "python_version": extra_state.get("python_version"),
        "torch_version": checkpoint.get("torch_version"),
        "resolved_device": checkpoint.get("resume_environment", {}).get(
            "resolved_device_type"
        ),
        "dtype": checkpoint.get("resume_environment", {}).get("parameter_dtype"),
        "parameters": parameters,
        "architecture": architecture,
        "metrics": dict(metrics),
    }


__all__ = ["canonical_sha256", "checkpoint_run_record"]
