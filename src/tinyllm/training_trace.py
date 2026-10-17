"""Bounded training experiments on disposable copies of registered checkpoints.

The dashboard process stays torch-free. Only a short-lived CPU worker loads the
model, creates a fresh optimizer and changes its in-memory copy of the weights.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from tinyllm.lifecycle import LifecycleError
from tinyllm.model_trace import TRACE_REGISTRY

TRAINING_TRACE_TIMEOUT = 45
_TRAINING_TRACE_SLOT = threading.BoundedSemaphore(1)
DEFAULT_TRAINING_REQUEST: dict[str, Any] = {
    "modelId": "pretrain",
    "question": "你好。",
    "answer": "你好。",
    "steps": 1,
    "inspectStep": None,
    "learningRate": 0.001,
    "weightDecay": 0.01,
    "clipNorm": 1.0,
    "seed": 1337,
    "parameterName": None,
    "parameterRow": None,
    "tokenIndex": None,
}


def validate_training_request(payload: Any) -> dict[str, Any]:
    """Reject unknown fields, non-finite hyperparameters and unsafe selectors."""
    if not isinstance(payload, dict) or set(payload) != set(DEFAULT_TRAINING_REQUEST):
        raise LifecycleError(400, "训练追踪请求字段不完整或包含未支持的字段。")
    model_id = payload["modelId"]
    if not isinstance(model_id, str) or model_id not in TRACE_REGISTRY:
        raise LifecycleError(400, "请选择已登记的基础模型或三个微调模型。")
    for key in ("question", "answer"):
        text = payload[key]
        if not isinstance(text, str) or not text.strip() or len(text) > 64:
            raise LifecycleError(400, "问题和参考答案必须是 1 到 64 个字符的非空文本。")
        if re.search(r"(?:^|\n)[問答]：", text):
            raise LifecycleError(400, "问题和答案不能包含保留的对话角色边界。")
    for key, lower, upper, nullable in (
        ("steps", 1, 12, False),
        ("inspectStep", 1, 12, True),
        ("seed", 0, 2**31 - 1, False),
        ("parameterRow", 0, 1_000_000, True),
        ("tokenIndex", 0, 63, True),
    ):
        value = payload[key]
        if nullable and value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not lower <= value <= upper
        ):
            raise LifecycleError(400, f"{key} 必须是 {lower} 到 {upper} 之间的整数。")
    if payload["inspectStep"] is not None and payload["inspectStep"] > payload["steps"]:
        raise LifecycleError(400, "inspectStep 不能超过 steps。")
    for key, lower, upper in (
        ("learningRate", 1e-6, 0.01),
        ("weightDecay", 0.0, 0.1),
        ("clipNorm", 0.1, 10.0),
    ):
        value = payload[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not lower <= value <= upper
        ):
            raise LifecycleError(400, f"{key} 必须在 {lower} 到 {upper} 之间。")
    name = payload["parameterName"]
    if name is not None and (
        not isinstance(name, str)
        or len(name) > 160
        or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_0-9]+)*", name) is None
    ):
        raise LifecycleError(400, "parameterName 必须为空或模型参数名称。")
    return dict(payload)


def training_trace_from_registry(
    project_root: Path | str, payload: Any
) -> dict[str, Any]:
    """Run a bounded, allowlisted experiment without writing any checkpoint."""
    request = validate_training_request(payload)
    root = Path(project_root).resolve()
    checkpoint = root / TRACE_REGISTRY[request["modelId"]][0]
    if not checkpoint.is_file():
        raise LifecycleError(404, "本机缺少此模型权重；可以查看已捕获的真实训练步骤。")
    if not _TRAINING_TRACE_SLOT.acquire(blocking=False):
        raise LifecycleError(409, "已有一次训练实验正在计算，请稍后重试。")
    try:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "src")
        environment["OMP_NUM_THREADS"] = "1"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tinyllm.training_trace_worker",
                "--project-root",
                str(root),
            ],
            input=json.dumps(request, ensure_ascii=False),
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=TRAINING_TRACE_TIMEOUT,
            check=False,
        )
        try:
            value = json.loads(result.stdout)
        except ValueError as exc:
            raise LifecycleError(502, "训练进程未返回有效的张量追踪。") from exc
        if result.returncode:
            message = value.get("error") if isinstance(value, dict) else None
            raise LifecycleError(
                422, message if isinstance(message, str) else "当前输入无法训练。"
            )
        if not isinstance(value, dict) or value.get("schemaVersion") != 2:
            raise LifecycleError(502, "训练进程返回的追踪格式无效。")
        return value
    except subprocess.TimeoutExpired as exc:
        raise LifecycleError(504, "本机训练实验超时，请减少步数后重试。") from exc
    except OSError as exc:
        raise LifecycleError(503, "无法启动本机训练实验进程。") from exc
    finally:
        _TRAINING_TRACE_SLOT.release()
