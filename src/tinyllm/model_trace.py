"""Bounded, read-only model inspection through registered local checkpoints.

This HTTP-facing module deliberately does not import torch. Real tensor capture
runs in a short-lived CPU worker so the dashboard remains light and responsive.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from tinyllm.lifecycle import CHAT_REGISTRY, PRETRAIN, LifecycleError

TRACE_REGISTRY = {
    "pretrain": (f"{PRETRAIN}/checkpoints/latest.pt", "中文基础预训练"),
    **CHAT_REGISTRY,
}
TRACE_TIMEOUT = 45
_TRACE_SLOT = threading.BoundedSemaphore(1)


def validate_trace_request(payload: Any) -> dict[str, Any]:
    """Validate the public request before loading any model or launching work."""
    fields = {"modelId", "text", "mode", "tokenIndex"}
    if not isinstance(payload, dict) or set(payload) != fields:
        raise LifecycleError(400, "追踪请求仅接受 modelId、text、mode、tokenIndex。")
    model_id = payload["modelId"]
    if not isinstance(model_id, str) or model_id not in TRACE_REGISTRY:
        raise LifecycleError(400, "请选择已登记的基础模型或三个微调模型。")
    text, mode, token_index = payload["text"], payload["mode"], payload["tokenIndex"]
    if not isinstance(text, str) or not text.strip() or not 1 <= len(text) <= 56:
        raise LifecycleError(400, "输入必须是 1 到 56 个字符的非空文本。")
    if mode not in ("chat", "text"):
        raise LifecycleError(400, "mode 必须为 chat 或 text。")
    if mode == "chat" and re.search(r"(?:^|\n)[問答]：", text):
        raise LifecycleError(400, "问题不能包含保留的对话角色边界。")
    if token_index is not None and (
        isinstance(token_index, bool)
        or not isinstance(token_index, int)
        or not 0 <= token_index < 64
    ):
        raise LifecycleError(400, "tokenIndex 必须为空或 0 到 63 之间的整数。")
    return dict(payload)


def trace_from_registry(project_root: Path | str, payload: Any) -> dict[str, Any]:
    """Capture an allowlisted checkpoint without accepting a user-supplied path."""
    request = validate_trace_request(payload)
    root = Path(project_root).resolve()
    checkpoint = root / TRACE_REGISTRY[request["modelId"]][0]
    if not checkpoint.is_file():
        raise LifecycleError(404, "本机缺少此模型权重；可以查看已捕获的真实示例。")
    if not _TRACE_SLOT.acquire(blocking=False):
        raise LifecycleError(409, "已有一次模型追踪正在计算，请稍后重试。")
    try:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "src")
        environment["OMP_NUM_THREADS"] = "1"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tinyllm.model_trace_worker",
                "--project-root",
                str(root),
            ],
            input=json.dumps(request, ensure_ascii=False),
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=TRACE_TIMEOUT,
            check=False,
        )
        try:
            value = json.loads(result.stdout)
        except ValueError as exc:
            raise LifecycleError(502, "模型进程未返回有效的张量追踪。") from exc
        if result.returncode:
            message = value.get("error") if isinstance(value, dict) else None
            raise LifecycleError(
                422, message if isinstance(message, str) else "当前输入无法追踪。"
            )
        if not isinstance(value, dict) or value.get("schemaVersion") != 1:
            raise LifecycleError(502, "模型进程返回的追踪格式无效。")
        return value
    except subprocess.TimeoutExpired as exc:
        raise LifecycleError(504, "本机模型追踪超时，请稍后重试。") from exc
    except OSError as exc:
        raise LifecycleError(503, "无法启动本机模型追踪进程。") from exc
    finally:
        _TRACE_SLOT.release()
