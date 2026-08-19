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

CHECKPOINT_FORMAT_VERSION = 1


def tokenizer_fingerprint(tokenizer: Tokenizer) -> str:
    """Hash canonical tokenizer state rather than a machine-local path."""

    serialized = json.dumps(
        tokenizer.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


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
    best_validation_loss: float | None,
    extra_state: dict[str, Any] | None = None,
) -> None:
    """Atomically save every state needed to resume an experiment."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config": config,
        "tokenizer": tokenizer.to_dict(),
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "tokenizer_path": None if tokenizer_path is None else str(tokenizer_path),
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
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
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
