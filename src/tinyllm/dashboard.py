"""Loopback-only HTTP API for running and observing real TinyGPT experiments."""

from __future__ import annotations

import argparse
import copy
import ipaddress
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from tinyllm.lifecycle import (
    LifecycleError,
    chat_from_registry,
    collect_lifecycle,
)
from tinyllm.model_trace import trace_from_registry
from tinyllm.training_trace import training_trace_from_registry

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = {"preparing", "running", "stopping"}
TERMINAL = {"completed", "stopped", "failed"}
RUN_ID = re.compile(r"run-[a-f0-9]{12}\Z")
MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_CORPUS_CHARACTERS = 2_000_000
GENERATE_TIMEOUT = 90
STOP_TIMEOUT = 20


class APIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def json_bytes(value: Any) -> bytes:
    return json.dumps(
        json_safe(value), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as output:
        output.write(json_bytes(value))
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def available_devices() -> list[str]:
    import torch

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def number(
    value: Any, name: str, low: float, high: float, *, integer: bool = False
) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        or not low <= value <= high
        or (integer and not isinstance(value, int))
    ):
        kind = "整数" if integer else "数值"
        raise APIError(400, f"{name} 必须是 {low:g} 到 {high:g} 之间的{kind}。")
    return value


def validate_train_request(
    payload: Any, devices: list[str], *, default_corpus: str
) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "name": "网页训练",
        "corpusText": default_corpus,
        "nLayers": 2,
        "dModel": 64,
        "nHeads": 4,
        "dFf": 256,
        "contextLength": 64,
        "batchSize": 8,
        "maxSteps": 500,
        "learningRate": 0.001,
        "minLearningRate": 0.0001,
        "dropout": 0.0,
        "weightDecay": 0.1,
        "gradientClip": 1.0,
        "warmupSteps": 20,
        "evalInterval": 50,
        "seed": 1337,
        "device": "auto",
        "previewPrompt": "研究员",
        "previewTokens": 24,
    }
    if not isinstance(payload, dict):
        raise APIError(400, "训练请求必须是 JSON 对象。")
    optional_fields = {"tokenizerCorpusText", "corpusSource"}
    unknown = set(payload) - (set(defaults) | optional_fields)
    if unknown:
        raise APIError(400, f"未知训练参数：{', '.join(sorted(unknown))}")
    request = {**defaults, **payload}
    text_limits = {
        "name": 120,
        "corpusText": MAX_CORPUS_CHARACTERS,
        "previewPrompt": 2000,
        "tokenizerCorpusText": MAX_CORPUS_CHARACTERS,
        "corpusSource": 2000,
    }
    for key, limit in text_limits.items():
        if key not in request:
            continue
        value = request[key]
        if isinstance(value, str) and key in {"corpusText", "tokenizerCorpusText"}:
            value = value.replace("\r\n", "\n").replace("\r", "\n")
            request[key] = value
        if not isinstance(value, str) or len(value) > limit:
            raise APIError(400, f"{key} 必须是最多 {limit} 字符的文本。")
    if not request["name"].strip():
        raise APIError(400, "实验名称不能为空。")
    if "tokenizerCorpusText" in request and len(request["tokenizerCorpusText"]) < 2:
        raise APIError(400, "tokenizerCorpusText 至少需要 2 个字符以划分训练词表语料。")
    for key, low, high in (
        ("nLayers", 1, 8),
        ("dModel", 32, 512),
        ("nHeads", 1, 16),
        ("dFf", 32, 2048),
        ("contextLength", 8, 128),
        ("batchSize", 1, 32),
        ("maxSteps", 1, 10000),
        ("warmupSteps", 0, 9999),
        ("evalInterval", 1, 10000),
        ("seed", 0, 2**32 - 1),
        ("previewTokens", 1, 80),
    ):
        number(request[key], key, low, high, integer=True)
    for key, low, high in (
        ("learningRate", 0, 0.02),
        ("minLearningRate", 0, 0.02),
        ("dropout", 0, 1),
        ("weightDecay", 0, 10),
        ("gradientClip", 0, 10),
    ):
        number(request[key], key, low, high)
    if request["learningRate"] == 0 or request["gradientClip"] == 0:
        raise APIError(400, "learningRate 和 gradientClip 必须大于 0。")
    if request["minLearningRate"] > request["learningRate"]:
        raise APIError(400, "minLearningRate 不能大于 learningRate。")
    if request["dropout"] >= 1:
        raise APIError(400, "dropout 必须小于 1。")
    if request["warmupSteps"] >= request["maxSteps"]:
        raise APIError(400, "warmupSteps 必须小于 maxSteps。")
    if request["evalInterval"] > request["maxSteps"]:
        raise APIError(400, "evalInterval 不能大于 maxSteps。")
    if request["dModel"] % request["nHeads"]:
        raise APIError(400, "dModel 必须能被 nHeads 整除。")
    if not isinstance(request["device"], str) or request["device"] not in [
        "auto",
        *devices,
    ]:
        raise APIError(400, "请求的设备不可用，请选择 auto 或当前可用设备。")
    text = request["corpusText"]
    split = int(len(text) * 0.9)
    # Each split appends EOS; a context needs one extra next-token target.
    if min(split + 1, len(text) - split + 1) < request["contextLength"] + 1:
        raise APIError(
            400, "语料太短，90%/10% 切分后训练集和验证集均需容纳完整上下文。"
        )
    d_model, d_ff = request["dModel"], request["dFf"]
    vocabulary_text = request.get("tokenizerCorpusText", text)
    vocabulary_split = int(len(vocabulary_text) * 0.9)
    vocab = len(set(vocabulary_text[:vocabulary_split])) + 3
    parameters = (
        vocab * d_model
        + request["contextLength"] * d_model
        + request["nLayers"]
        * (4 * d_model**2 + 2 * d_model * d_ff + 9 * d_model + d_ff)
        + 2 * d_model
    )
    if parameters > 50_000_000:
        raise APIError(400, f"模型约 {parameters:,} 个参数，超过网页训练的 50M 上限。")
    return request


def experiment_config(request: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    return {
        "name": request["name"],
        "seed": request["seed"],
        "data": {
            "train_files": [str(run_dir / "corpus.txt")],
            "validation_fraction": 0.1,
            "cleaning": "none",
            "add_eos_between_documents": True,
            "cache_enabled": True,
            "cache_dir": str(run_dir / "cache"),
        },
        "tokenizer": {"type": "char", "path": str(run_dir / "tokenizer.json")},
        "model": {
            "type": "gpt",
            "context_length": request["contextLength"],
            "n_layers": request["nLayers"],
            "d_model": request["dModel"],
            "n_heads": request["nHeads"],
            "d_ff": request["dFf"],
            "dropout": request["dropout"],
            "bias": True,
            "tie_embeddings": True,
            "norm_type": "layernorm",
            "position_encoding": "learned",
            "mlp_type": "gelu",
        },
        "training": {
            "batch_size": request["batchSize"],
            "max_steps": request["maxSteps"],
            "learning_rate": request["learningRate"],
            "min_learning_rate": request["minLearningRate"],
            "weight_decay": request["weightDecay"],
            "gradient_clip": request["gradientClip"],
            "lr_schedule": "cosine",
            "warmup_steps": request["warmupSteps"],
            "eval_interval": request["evalInterval"],
            "eval_batches": 5,
            "log_interval": 1,
            "checkpoint_interval": request["evalInterval"],
            "checkpoint_dir": str(run_dir / "checkpoints"),
            "log_path": str(run_dir / "metrics.jsonl"),
            "device": request["device"],
        },
    }


class DashboardManager:
    """Own child processes, persist event journals, and multiplex SSE readers."""

    def __init__(self, runs_root: Path | str | None = None) -> None:
        self.runs_root = Path(runs_root or ROOT / "artifacts" / "live-runs").resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.devices = available_devices()
        self.default_corpus = (ROOT / "data" / "sample.txt").read_text(encoding="utf-8")
        self.condition = threading.Condition(threading.RLock())
        self.runs: dict[str, dict[str, Any]] = {}
        self.events: dict[str, list[dict[str, Any]]] = {}
        self.processes: dict[str, subprocess.Popen[str]] = {}
        self.collectors: dict[str, threading.Thread] = {}
        self.generators: set[subprocess.Popen[str]] = set()
        self.generation_lock = threading.Lock()
        self.active_run_id: str | None = None
        self.closed = False
        self._restore()

    def _run_dir(self, run_id: str) -> Path:
        if not RUN_ID.fullmatch(run_id) or run_id not in self.runs:
            raise APIError(404, "找不到此训练任务。")
        return self.runs_root / run_id

    def _persist(self, run_id: str) -> None:
        # Large corpus content is already durably stored in request.json.
        metadata = {
            key: value for key, value in self.runs[run_id].items() if key != "config"
        }
        atomic_json(self.runs_root / run_id / "metadata.json", metadata)

    def _restore(self) -> None:
        for directory in sorted(self.runs_root.iterdir()):
            if (
                not directory.is_dir()
                or directory.is_symlink()
                or not RUN_ID.fullmatch(directory.name)
            ):
                continue
            try:
                metadata = json.loads((directory / "metadata.json").read_text("utf-8"))
                request = json.loads((directory / "request.json").read_text("utf-8"))
                run_id = directory.name
                if metadata["id"] != run_id:
                    continue
                self.runs[run_id] = {**metadata, "config": request}
                events = []
                journal = directory / "events.jsonl"
                if journal.exists():
                    for line in journal.read_text("utf-8").splitlines():
                        try:
                            event = json.loads(line)
                        except ValueError:
                            break  # An interrupted final append is not an event.
                        if event.get("sequence") != len(events) + 1:
                            break
                        events.append(event)
                self.events[run_id] = events
                # Rebuild small metadata fields from the durable event journal.
                for event in events:
                    if event["type"] == "status":
                        for key in (
                            "status",
                            "parameters",
                            "device",
                            "error",
                            "bestStep",
                        ):
                            if key in event["data"]:
                                self.runs[run_id][key] = event["data"][key]
                    self._apply(run_id, event["data"])
                if self.runs[run_id]["status"] in ACTIVE:
                    self.runs[run_id]["status"] = "failed"
                    self.runs[run_id]["error"] = (
                        "训练服务已重启，先前的训练进程已中断。"
                    )
                self._persist(run_id)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(
                    f"Cannot restore dashboard run {directory.name}: {exc}",
                    file=sys.stderr,
                )
                self.runs.pop(directory.name, None)
                self.events.pop(directory.name, None)

    def health(self) -> dict[str, Any]:
        with self.condition:
            return {
                "status": "ok",
                "devices": self.devices,
                "activeRunId": self.active_run_id,
            }

    def summaries(self) -> list[dict[str, Any]]:
        with self.condition:
            return copy.deepcopy(list(reversed(self.runs.values())))

    def detail(self, run_id: str) -> dict[str, Any]:
        with self.condition:
            self._run_dir(run_id)
            return copy.deepcopy(
                {"run": self.runs[run_id], "events": self.events[run_id]}
            )

    def _status(self, run_id: str) -> None:
        self._append(run_id, {"event": "status", **copy.deepcopy(self.runs[run_id])})

    def _apply(self, run_id: str, event: dict[str, Any]) -> None:
        summary = self.runs[run_id]
        event_type = event.get("event")
        if event_type == "run_start":
            if summary["status"] == "preparing":
                summary["status"] = "running"
            parameters = event.get("parameters")
            summary["parameters"] = (
                parameters.get("total") if isinstance(parameters, dict) else parameters
            )
            summary["device"] = event.get("device", summary["device"])
        if isinstance(event.get("step"), int):
            summary["step"] = max(summary["step"], event["step"])
        if event_type == "validation" and event.get("improved"):
            summary["bestStep"] = event.get("step")
        if event_type == "worker_error":
            summary["error"] = str(
                event.get("error") or event.get("message") or "训练进程出错。"
            )
        checkpoint_dir = self.runs_root / run_id / "checkpoints"
        summary["hasCheckpoint"] = any(
            (checkpoint_dir / f"{name}.pt").is_file() for name in ("latest", "best")
        )

    def _append(self, run_id: str, raw: dict[str, Any]) -> None:
        with self.condition:
            raw = json_safe(raw)
            previous_status = self.runs[run_id]["status"]
            if raw.get("event") == "status":
                data = {key: value for key, value in raw.items() if key != "event"}
            else:
                data = raw
                self._apply(run_id, raw)
            event = {
                "sequence": len(self.events[run_id]) + 1,
                "type": raw.get("event", "log"),
                "data": data,
            }
            journal = self.runs_root / run_id / "events.jsonl"
            with journal.open("ab") as output:
                output.write(json_bytes(event) + b"\n")
                output.flush()
                os.fsync(output.fileno())
            self.events[run_id].append(event)
            self._persist(run_id)
            self.condition.notify_all()
            if (
                raw.get("event") != "status"
                and self.runs[run_id]["status"] != previous_status
            ):
                self._status(run_id)

    def create(self, payload: Any) -> dict[str, Any]:
        request = validate_train_request(
            payload, self.devices, default_corpus=self.default_corpus
        )
        with self.condition:
            if self.closed:
                raise APIError(503, "训练服务正在关闭。")
            if self.active_run_id is not None:
                raise APIError(409, "已有训练任务正在运行，请等待完成或先停止它。")
            run_id = f"run-{uuid.uuid4().hex[:12]}"
            run_dir = self.runs_root / run_id
            run_dir.mkdir()
            atomic_json(run_dir / "request.json", request)
            (run_dir / "corpus.txt").write_text(request["corpusText"], encoding="utf-8")
            # JSON is valid YAML and avoids introducing another server dependency.
            atomic_json(run_dir / "config.yaml", experiment_config(request, run_dir))
            summary = {
                "id": run_id,
                "name": request["name"],
                "status": "preparing",
                "config": request,
                "step": 0,
                "maxSteps": request["maxSteps"],
                "parameters": None,
                "device": None,
                "error": None,
                "hasCheckpoint": False,
                "bestStep": None,
            }
            self.runs[run_id] = summary
            self.events[run_id] = []
            self.active_run_id = run_id
            self._status(run_id)
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "tinyllm.dashboard_worker",
                        "--run-dir",
                        str(run_dir),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=ROOT,
                    env=self._child_env(),
                )
            except OSError as exc:
                summary.update(status="failed", error=f"无法启动训练进程：{exc}")
                self.active_run_id = None
                self._status(run_id)
                raise APIError(500, summary["error"]) from exc
            self.processes[run_id] = process
            collector = threading.Thread(
                target=self._collect, args=(run_id, process), daemon=True
            )
            self.collectors[run_id] = collector
            collector.start()
            return copy.deepcopy(summary)

    @staticmethod
    def _child_env() -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        return env

    def _collect(self, run_id: str, process: subprocess.Popen[str]) -> None:
        run_dir = self.runs_root / run_id
        saw_end = False
        was_stopped = False
        tail: list[str] = []
        try:
            assert process.stdout is not None
            with (run_dir / "worker.log").open("a", encoding="utf-8") as log:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    tail = (tail + [line.strip()])[-8:]
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict) or not isinstance(
                        event.get("event"), str
                    ):
                        continue
                    self._append(run_id, event)
                    if event["event"] == "run_end":
                        saw_end = True
                        was_stopped = bool(event.get("stopped"))
            return_code = process.wait()
            with self.condition:
                summary = self.runs[run_id]
                if return_code != 0 or not saw_end or summary["error"]:
                    summary["status"] = "failed"
                    if not summary["error"]:
                        diagnostic = "\n".join(tail)[-2500:]
                        summary["error"] = (
                            f"训练进程退出（代码 {return_code}）。{diagnostic}"
                        )
                else:
                    summary["status"] = "stopped" if was_stopped else "completed"
                self.processes.pop(run_id, None)
                if self.active_run_id == run_id:
                    self.active_run_id = None
                self._status(run_id)
        except Exception as exc:
            with self.condition:
                self.runs[run_id].update(
                    status="failed", error=f"无法读取训练事件：{exc}"
                )
                self.processes.pop(run_id, None)
                if self.active_run_id == run_id:
                    self.active_run_id = None
                self._status(run_id)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        finally:
            if process.stdout is not None:
                process.stdout.close()
            with self.condition:
                self.collectors.pop(run_id, None)
                self.condition.notify_all()

    def stop(self, run_id: str) -> dict[str, Any]:
        with self.condition:
            run_dir = self._run_dir(run_id)
            summary = self.runs[run_id]
            if summary["status"] in TERMINAL:
                return copy.deepcopy(summary)
            if summary["status"] != "stopping":
                (run_dir / "STOP").touch()
                summary["status"] = "stopping"
                self._status(run_id)
                process = self.processes.get(run_id)
                if process is not None:
                    threading.Thread(
                        target=self._stop_watchdog, args=(process,), daemon=True
                    ).start()
            return copy.deepcopy(summary)

    @staticmethod
    def _stop_watchdog(process: subprocess.Popen[str]) -> None:
        try:
            process.wait(timeout=STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    def generate(self, run_id: str, payload: Any) -> dict[str, Any]:
        with self.condition:
            run_dir = self._run_dir(run_id)
            config = self.runs[run_id]["config"]
            corpus = config.get("tokenizerCorpusText", config["corpusText"])
            vocab_size = len(set(corpus[: int(len(corpus) * 0.9)])) + 3
        defaults: dict[str, Any] = {
            "prompt": "研究员",
            "maxNewTokens": 80,
            "temperature": 0.8,
            "topK": 20,
            "topP": 0.95,
            "seed": 1337,
            "checkpoint": "latest",
        }
        if not isinstance(payload, dict) or set(payload) - set(defaults):
            raise APIError(400, "生成请求包含未知参数，或不是 JSON 对象。")
        request = {**defaults, **payload}
        if not isinstance(request["prompt"], str) or len(request["prompt"]) > 2000:
            raise APIError(400, "prompt 必须是最多 2000 字符的文本。")
        number(request["maxNewTokens"], "maxNewTokens", 1, 80, integer=True)
        number(request["temperature"], "temperature", 0.01, 5)
        number(request["topP"], "topP", 0.001, 1)
        number(request["seed"], "seed", 0, 2**32 - 1, integer=True)
        if request["topK"] is not None:
            number(request["topK"], "topK", 1, 200000, integer=True)
        if request["checkpoint"] not in ("latest", "best"):
            raise APIError(400, "checkpoint 必须是 latest 或 best。")
        if not self.generation_lock.acquire(blocking=False):
            raise APIError(409, "已有文本生成请求正在运行，请稍后再试。")
        try:
            checkpoint = request["checkpoint"]
            path = run_dir / "checkpoints" / f"{checkpoint}.pt"
            if checkpoint == "latest" and not path.is_file():
                checkpoint = "best"
                path = run_dir / "checkpoints" / "best.pt"
            if not path.is_file() or path.is_symlink():
                raise APIError(
                    409, "此任务尚未保存可用检查点，请等到首次验证或训练完成。"
                )
            with tempfile.TemporaryDirectory(
                prefix="generation-", dir=run_dir
            ) as temporary:
                snapshot = Path(temporary) / "checkpoint.pt"
                # Training atomically replaces checkpoints; copying an opened
                # inode pins one exact version for both step metadata and text.
                with path.open("rb") as source, snapshot.open("wb") as target:
                    shutil.copyfileobj(source, target)
                command = (
                    "import json,sys; from tinyllm.checkpoint import load_checkpoint; "
                    "from tinyllm.generate import main; "
                    "p=load_checkpoint(sys.argv[1],map_location='cpu'); "
                    "print(json.dumps({'step':int(p['step'])}),flush=True); del p; "
                    "sys.argv=['tinyllm.generate',*sys.argv[2:]]; main()"
                )
                args = [
                    sys.executable,
                    "-u",
                    "-c",
                    command,
                    str(snapshot),
                    "--checkpoint",
                    str(snapshot),
                    "--json",
                    "--device",
                    "cpu",
                    "--prompt",
                    request["prompt"],
                    "--max-new-tokens",
                    str(request["maxNewTokens"]),
                    "--temperature",
                    str(request["temperature"]),
                    "--top-p",
                    str(request["topP"]),
                    "--seed",
                    str(request["seed"]),
                ]
                if request["topK"] is not None:
                    args.extend(["--top-k", str(min(request["topK"], vocab_size))])
                with self.condition:
                    if self.closed:
                        raise APIError(503, "训练服务正在关闭。")
                    process = subprocess.Popen(
                        args,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        cwd=ROOT,
                        env=self._child_env(),
                    )
                    self.generators.add(process)
                try:
                    stdout, stderr = process.communicate(timeout=GENERATE_TIMEOUT)
                except subprocess.TimeoutExpired as exc:
                    process.kill()
                    process.communicate()
                    raise APIError(504, "文本生成超时，请减少生成长度后重试。") from exc
                finally:
                    with self.condition:
                        self.generators.discard(process)
                if process.returncode != 0:
                    raise APIError(400, f"文本生成失败：{stderr.strip()[-2000:]}")
                try:
                    first, _, generated = stdout.partition("\n")
                    return {
                        "step": json.loads(first)["step"],
                        "checkpoint": checkpoint,
                        "prompt": request["prompt"],
                        "result": json.loads(generated),
                    }
                except (ValueError, KeyError) as exc:
                    raise APIError(
                        500, "生成进程返回了无效数据，请检查服务日志。"
                    ) from exc
        finally:
            self.generation_lock.release()

    def close(self) -> None:
        with self.condition:
            self.closed = True
            active = list(self.processes)
            training_processes = list(self.processes.values())
            collectors = list(self.collectors.values())
            generators = list(self.generators)
        for run_id in active:
            self.stop(run_id)
        for process in generators:
            if process.poll() is None:
                process.terminate()
        for process in [*training_processes, *generators]:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        for collector in collectors:
            collector.join(timeout=5)
        with self.condition:
            self.condition.notify_all()


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: DashboardHTTPServer

    def log_message(self, message: str, *args: Any) -> None:
        pass

    def _authorize(self) -> None:
        try:
            host = urlsplit("//" + self.headers.get("Host", ""))
            if not is_loopback(host.hostname) or host.username or host.password:
                raise ValueError
            origin = self.headers.get("Origin")
            if origin is not None:
                parsed = urlsplit(origin)
                if (
                    parsed.scheme not in {"http", "https"}
                    or not is_loopback(parsed.hostname)
                    or parsed.username
                    or parsed.password
                    or parsed.path not in {"", "/"}
                    or parsed.query
                    or parsed.fragment
                ):
                    raise ValueError
        except ValueError as exc:
            raise APIError(403, "此训练服务只接受来自本机页面的请求。") from exc

    def _json(self, status: int, value: Any) -> None:
        body = json_bytes(value)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> Any:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise APIError(400, "Content-Length 无效。") from exc
        if not 0 <= length <= MAX_BODY_BYTES:
            raise APIError(413, "请求正文超过 16 MiB。")
        if not length:
            return {}
        if self.headers.get_content_type() != "application/json":
            raise APIError(415, "请求必须使用 application/json。")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise APIError(400, "请求正文不是有效 JSON。") from exc

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    def _dispatch(self, method: str) -> None:
        try:
            self._authorize()
            parsed = urlsplit(self.path)
            path = parsed.path.rstrip("/")
            manager = self.server.manager
            if method == "GET" and path == "/api/health":
                self._json(200, manager.health())
                return
            if method == "GET" and path == "/api/lifecycle":
                self._json(200, collect_lifecycle(ROOT))
                return
            if method == "POST" and path == "/api/lifecycle/chat":
                try:
                    result = chat_from_registry(ROOT, self._body())
                except LifecycleError as exc:
                    raise APIError(exc.status, str(exc)) from exc
                self._json(200, result)
                return
            if method == "POST" and path == "/api/training-trace":
                try:
                    result = training_trace_from_registry(ROOT, self._body())
                except LifecycleError as exc:
                    raise APIError(exc.status, str(exc)) from exc
                self._json(200, result)
                return
            if method == "POST" and path == "/api/model-trace":
                try:
                    result = trace_from_registry(ROOT, self._body())
                except LifecycleError as exc:
                    raise APIError(exc.status, str(exc)) from exc
                self._json(200, result)
                return
            if path == "/api/runs":
                if method == "GET":
                    self._json(200, {"runs": manager.summaries()})
                    return
                if method == "POST":
                    self._json(202, {"run": manager.create(self._body())})
                    return
            match = re.fullmatch(
                r"/api/runs/(run-[a-f0-9]{12})(?:/(stop|events|generate))?", path
            )
            if match:
                run_id, action = match.groups()
                if method == "GET" and action is None:
                    self._json(200, manager.detail(run_id))
                    return
                if method == "POST" and action == "stop":
                    if self._body():
                        raise APIError(400, "停止请求不接受额外参数。")
                    self._json(200, {"run": manager.stop(run_id)})
                    return
                if method == "POST" and action == "generate":
                    self._json(200, manager.generate(run_id, self._body()))
                    return
                if method == "GET" and action == "events":
                    query = parse_qs(parsed.query)
                    try:
                        cursors = [
                            int(query.get("after", ["0"])[0]),
                            int(self.headers.get("Last-Event-ID", "0")),
                        ]
                        if min(cursors) < 0:
                            raise ValueError
                        after = max(cursors)
                    except ValueError as exc:
                        raise APIError(400, "事件游标必须是非负整数。") from exc
                    self._sse(run_id, after)
                    return
            raise APIError(404 if method in {"GET", "POST"} else 405, "找不到此 API。")
        except APIError as exc:
            self._json(exc.status, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception as exc:
            print(f"Dashboard API error: {exc}", file=sys.stderr)
            self._json(500, {"error": f"训练服务处理请求失败：{exc}"})

    def _sse(self, run_id: str, after: int) -> None:
        manager = self.server.manager
        manager.detail(run_id)  # Validate before starting the response.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        while True:
            with manager.condition:
                pending = [
                    event
                    for event in manager.events[run_id]
                    if event["sequence"] > after
                ]
                terminal = manager.runs[run_id]["status"] in TERMINAL
                if not pending and not terminal and not manager.closed:
                    manager.condition.wait(timeout=10)
                    pending = [
                        event
                        for event in manager.events[run_id]
                        if event["sequence"] > after
                    ]
                    terminal = manager.runs[run_id]["status"] in TERMINAL
            for event in pending:
                self.wfile.write(
                    f"id: {event['sequence']}\ndata: ".encode()
                    + json_bytes(event)
                    + b"\n\n"
                )
                self.wfile.flush()
                after = event["sequence"]
            if terminal or manager.closed:
                return
            if not pending:
                self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    manager: DashboardManager


def create_server(
    host: str = "127.0.0.1", port: int = 5181, manager: DashboardManager | None = None
) -> DashboardHTTPServer:
    if not is_loopback(host):
        raise ValueError("Dashboard server must listen on a loopback address")
    server_class = DashboardHTTPServer
    if ":" in host:

        class IPv6DashboardServer(DashboardHTTPServer):
            address_family = socket.AF_INET6

        server_class = IPv6DashboardServer
    server = server_class((host, port), DashboardHandler)
    server.manager = manager or DashboardManager()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5181)
    args = parser.parse_args()
    try:
        server = create_server(args.host, args.port)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot start training API: {exc}\n")

    def stop_server(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    print(f"TinyLLM training API: http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.manager.close()
        server.server_close()


if __name__ == "__main__":
    main()
