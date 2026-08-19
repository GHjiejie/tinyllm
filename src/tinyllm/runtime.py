"""Shared runtime utilities for training, evaluation, and generation."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, TextIO

import torch


def set_seed(seed: int) -> None:
    """Seed Python and every available PyTorch device."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(requested: str = "auto") -> torch.device:
    """Select an available CPU, CUDA, or Apple MPS backend."""

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    return torch.device(requested)


def resolve_inference_dtype(requested: str, device: torch.device) -> torch.dtype:
    """Validate a portable inference dtype for the selected backend."""

    dtype_by_name = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    try:
        dtype = dtype_by_name[requested]
    except KeyError as exc:
        raise ValueError(
            "Inference dtype must be float32, bfloat16, or float16"
        ) from exc
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("float16 inference is not supported on CPU")
    if (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("bfloat16 inference is not supported by this CUDA device")
    if device.type == "mps" and dtype == torch.bfloat16:
        raise ValueError("bfloat16 inference is not supported on MPS in TinyLLM v0.3")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported inference device: {device.type}")
    return dtype


def synchronize(device: torch.device) -> None:
    """Synchronize accelerator work before measuring wall-clock throughput."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def device_memory_bytes(device: torch.device) -> int | None:
    """Return allocated accelerator memory when the backend exposes it."""

    if device.type == "cuda":
        return int(torch.cuda.memory_allocated(device))
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return int(torch.mps.current_allocated_memory())
    return None


def safe_perplexity(loss: float) -> float:
    """Exponentiate loss without overflowing Python floats."""

    overflow_threshold = math.log(float.fromhex("0x1.fffffffffffffp+1023"))
    return math.exp(loss) if loss < overflow_threshold else math.inf


class JsonlLogger:
    """Append raw metrics as one JSON object per line and mirror to stdout."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO | None = None

    def __enter__(self) -> JsonlLogger:
        self._file = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *_: object) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def log(self, event: str, **metrics: Any) -> None:
        payload = {"event": event, "time": time.time(), **metrics}
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        print(serialized, flush=True)
        if self._file is None:
            raise RuntimeError("JsonlLogger must be used as a context manager")
        self._file.write(serialized + "\n")
        self._file.flush()
