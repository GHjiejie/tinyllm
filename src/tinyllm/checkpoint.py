"""Complete and portable TinyLLM checkpoint persistence."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tinyllm.tokenizer.base import Tokenizer

CHECKPOINT_FORMAT_VERSION = 2
CHECKPOINT_SCHEMA_REVISION = 2
SUPPORTED_CHECKPOINT_FORMATS = {1, 2}
RESUME_ENVIRONMENT_FIELDS = frozenset(
    {
        "resolved_device_type",
        "parameter_dtype",
        "torch_version",
        "deterministic_algorithms",
        "float32_matmul_precision",
        "cudnn_benchmark",
        "cudnn_deterministic",
    }
)


def tokenizer_fingerprint(tokenizer: Tokenizer) -> str:
    """Hash canonical tokenizer state rather than a machine-local path."""

    serialized = json.dumps(
        tokenizer.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def resume_signature(config: dict[str, Any]) -> str:
    """Hash only settings that determine the subsequent optimization trajectory."""

    training = config["training"]
    training_keys = (
        "batch_size",
        "max_steps",
        "learning_rate",
        "min_learning_rate",
        "weight_decay",
        "gradient_clip",
        "lr_schedule",
        "warmup_steps",
        "device",
    )
    payload = {
        "seed": config["seed"],
        "model": config["model"],
        "optimizer": "AdamW",
        "training": {key: training[key] for key in training_keys},
    }
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def resume_environment(
    device: torch.device, parameter_dtype: torch.dtype
) -> dict[str, Any]:
    """Describe runtime settings required to substantiate an exact resume."""

    return {
        "resolved_device_type": device.type,
        "parameter_dtype": str(parameter_dtype),
        "torch_version": str(torch.__version__),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }


def _validated_rng_state(state: object) -> torch.Tensor:
    if (
        not isinstance(state, torch.Tensor)
        or state.dtype != torch.uint8
        or state.ndim != 1
    ):
        raise ValueError(
            "Checkpoint train batch sampler RNG state is missing or invalid"
        )
    try:
        probe = torch.Generator(device="cpu")
        probe.set_state(state.cpu())
    except RuntimeError as exc:
        raise ValueError(
            "Checkpoint train batch sampler RNG state is missing or invalid"
        ) from exc
    return state.cpu()


def git_revision() -> str | None:
    """Return the checked-out Git commit when available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    revision = result.stdout.strip()
    if not revision:
        return None
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return f"{revision}-dirty" if dirty else revision


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    config: dict[str, Any],
    tokenizer: Tokenizer,
    tokenizer_path: str | Path | None,
    data_fingerprint: str,
    resume_signature_value: str,
    resume_environment_value: dict[str, Any],
    train_batcher_rng_state: torch.Tensor,
    best_validation_loss: float | None,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Atomically save every state needed to resume an experiment."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    missing_environment = sorted(
        RESUME_ENVIRONMENT_FIELDS - set(resume_environment_value)
    )
    if missing_environment:
        raise ValueError(
            "Resume environment is missing fields: " + ", ".join(missing_environment)
        )
    validated_batcher_state = _validated_rng_state(train_batcher_rng_state)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "schema_revision": CHECKPOINT_SCHEMA_REVISION,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config": config,
        "tokenizer": tokenizer.to_dict(),
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "tokenizer_path": None if tokenizer_path is None else str(tokenizer_path),
        "data_fingerprint": data_fingerprint,
        "resume_signature": resume_signature_value,
        "resume_environment": resume_environment_value,
        "train_batcher_rng_state": validated_batcher_state,
        "best_validation_loss": best_validation_loss,
        "python_random_state": random.getstate(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "mps_random_state": (
            torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
        ),
        "git_revision": git_revision(),
        "torch_version": torch.__version__,
        "extra_state": extra_state or {},
    }
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    """Load a checkpoint and reject unknown formats."""

    checkpoint_path = Path(path)
    try:
        payload = torch.load(
            checkpoint_path, map_location=map_location, weights_only=False
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a mapping")
    format_version = payload.get("format_version")
    if format_version not in SUPPORTED_CHECKPOINT_FORMATS:
        raise ValueError("Unsupported checkpoint format version")
    required = {
        "model_state",
        "optimizer_state",
        "step",
        "tokens_seen",
        "config",
        "tokenizer",
        "tokenizer_fingerprint",
        "best_validation_loss",
        "python_random_state",
        "torch_random_state",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Checkpoint is missing fields: {', '.join(missing)}")
    if format_version >= 2:
        v2_required = {"data_fingerprint", "resume_signature"}
        missing_v2 = sorted(v2_required - set(payload))
        if missing_v2:
            raise ValueError(
                f"Checkpoint v2 is missing fields: {', '.join(missing_v2)}"
            )
    return payload


def restore_random_state(checkpoint: dict[str, Any]) -> None:
    """Restore Python, CPU, and (when present) CUDA random-number state."""

    random.setstate(checkpoint["python_random_state"])
    torch.set_rng_state(checkpoint["torch_random_state"].cpu())
    cuda_state = checkpoint.get("cuda_random_state")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)
    mps_state = checkpoint.get("mps_random_state")
    if mps_state is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(mps_state.cpu())


def validate_checkpoint_tokenizer(
    checkpoint: dict[str, Any], tokenizer: Tokenizer
) -> None:
    """Prevent silent resume with incompatible token IDs."""

    actual = tokenizer_fingerprint(tokenizer)
    expected = checkpoint["tokenizer_fingerprint"]
    if actual != expected:
        raise ValueError(
            "Configured tokenizer does not match the tokenizer embedded in checkpoint"
        )


def validate_checkpoint_data(checkpoint: dict[str, Any], data_fingerprint: str) -> None:
    """Reject resume when source contents or tokenization settings changed."""

    expected = checkpoint.get("data_fingerprint")
    if expected is None:
        raise ValueError("Legacy checkpoint has no data fingerprint")
    if expected != data_fingerprint:
        raise ValueError("Checkpoint data fingerprint does not match current data")


def validate_resume_signature(checkpoint: dict[str, Any], signature: str) -> None:
    """Reject resume when an optimization-trajectory setting changed."""

    expected = checkpoint.get("resume_signature")
    if expected is None:
        raise ValueError("Legacy checkpoint has no exact-resume signature")
    if expected != signature:
        raise ValueError(
            "Checkpoint resume signature does not match current optimization config"
        )


def validate_resume_environment(
    checkpoint: dict[str, Any], environment: dict[str, Any]
) -> None:
    """Reject an exact-resume claim when runtime identity cannot be matched."""

    expected = checkpoint.get("resume_environment")
    if not isinstance(expected, dict):
        raise ValueError("Checkpoint has no exact-resume environment")
    differing = sorted(
        key
        for key in set(expected) | set(environment)
        if expected.get(key) != environment.get(key)
    )
    if differing:
        raise ValueError(
            "Checkpoint resume environment does not match current runtime: "
            + ", ".join(differing)
        )


def validate_train_batcher_rng_state(
    checkpoint: dict[str, Any],
) -> torch.Tensor:
    """Return a usable private sampler RNG state or reject exact resume."""

    state = checkpoint.get("train_batcher_rng_state")
    if state is None:
        state = checkpoint.get("extra_state", {}).get("train_batcher_rng_state")
    return _validated_rng_state(state)
