from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from tinyllm.dashboard import (
    MAX_BODY_BYTES,
    MAX_CORPUS_CHARACTERS,
    APIError,
    DashboardManager,
    atomic_json,
    create_server,
    validate_train_request,
)


@pytest.fixture
def api(tmp_path: Path) -> Iterator[tuple[str, DashboardManager]]:
    manager = DashboardManager(tmp_path / "runs")
    server = create_server("127.0.0.1", 0, manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", manager
    finally:
        server.shutdown()
        manager.close()
        server.server_close()
        thread.join(timeout=3)


def request(
    base: str,
    path: str,
    payload: Any = None,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    body = (
        None
        if payload is None
        else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    )
    req = Request(
        base + path,
        data=body,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        response = urlopen(req, timeout=40)
    except HTTPError as exc:
        return exc.code, json.load(exc)
    with response:
        return response.status, json.load(response)


def stream(
    base: str, run_id: str, *, after: int = 0, last_event_id: int | None = None
) -> list[dict[str, Any]]:
    req = Request(
        f"{base}/api/runs/{run_id}/events?after={after}",
        headers={} if last_event_id is None else {"Last-Event-ID": str(last_event_id)},
    )
    events = []
    with urlopen(req, timeout=40) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        for line in response:
            if line.startswith(b"data: "):
                events.append(json.loads(line[len(b"data: ") :]))
    return events


def small_request(**changes: Any) -> dict[str, Any]:
    return {
        "name": "API CPU test",
        "device": "cpu",
        "nLayers": 1,
        "dModel": 32,
        "nHeads": 2,
        "dFf": 64,
        "contextLength": 8,
        "batchSize": 2,
        "maxSteps": 4,
        "warmupSteps": 0,
        "evalInterval": 2,
        "previewTokens": 4,
        **changes,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"command": "touch no"},
        {"corpusPath": "/tmp/corpus"},
        {"nLayers": 0},
        {"dModel": 63},
        {"nHeads": True},
        {"dFf": 4096},
        {"contextLength": 129},
        {"maxSteps": 0},
        {"maxSteps": 10**400},
        {"learningRate": float("nan")},
        {"learningRate": 0},
        {"minLearningRate": 0.01},
        {"dropout": 1},
        {"gradientClip": 0},
        {"warmupSteps": 4},
        {"evalInterval": 5},
        {"corpusText": "too short"},
        {"device": "not-a-device"},
        {"previewTokens": 81},
    ],
)
def test_invalid_requests_are_rejected_before_start(changes: dict[str, Any]) -> None:
    with pytest.raises(APIError) as failure:
        validate_train_request(
            small_request(**changes), ["cpu"], default_corpus="sample corpus " * 100
        )
    assert failure.value.status == 400


def test_parameter_limit_does_not_allocate_a_large_model() -> None:
    corpus = "".join(chr(0x1000 + index) for index in range(110000))
    with pytest.raises(APIError, match="50M"):
        validate_train_request(
            small_request(corpusText=corpus, dModel=512, nHeads=8),
            ["cpu"],
            default_corpus=corpus,
        )


def test_optional_shared_corpus_is_normalized_and_remains_optional() -> None:
    default_text = "研究员甲乙丙丁\r\n" * 100
    old = validate_train_request(small_request(), ["cpu"], default_corpus=default_text)
    assert "tokenizerCorpusText" not in old and "corpusSource" not in old
    assert "\r" not in old["corpusText"]
    reference = "甲乙\r\n丙丁\r天地" * 20
    request = validate_train_request(
        small_request(
            corpusText=default_text,
            tokenizerCorpusText=reference,
            corpusSource="Project Gutenberg《中文测试语料》",
        ),
        ["cpu"],
        default_corpus=default_text,
    )
    assert request["corpusText"] == default_text.replace("\r\n", "\n")
    assert request["tokenizerCorpusText"] == reference.replace("\r\n", "\n").replace(
        "\r", "\n"
    )
    assert request["corpusSource"] == "Project Gutenberg《中文测试语料》"


def test_two_million_character_limits_support_real_large_corpora() -> None:
    text = "中" * MAX_CORPUS_CHARACTERS
    result = validate_train_request(
        small_request(corpusText=text, tokenizerCorpusText=text),
        ["cpu"],
        default_corpus="unused",
    )
    assert len(result["corpusText"]) == MAX_CORPUS_CHARACTERS
    assert len(result["tokenizerCorpusText"]) == MAX_CORPUS_CHARACTERS
    for field in ("corpusText", "tokenizerCorpusText"):
        with pytest.raises(APIError, match=field):
            validate_train_request(
                small_request(**{field: text + "文"}),
                ["cpu"],
                default_corpus="研究员甲乙丙丁" * 100,
            )


@pytest.mark.parametrize(
    "optional",
    [
        {"tokenizerCorpusText": ""},
        {"tokenizerCorpusText": "字"},
        {"tokenizerCorpusText": None},
        {"corpusSource": 123},
        {"corpusSource": "来" * 2001},
    ],
)
def test_optional_corpus_fields_reject_invalid_values(optional: dict[str, Any]) -> None:
    with pytest.raises(APIError) as failure:
        validate_train_request(
            small_request(**optional), ["cpu"], default_corpus="研究员甲乙丙丁" * 100
        )
    assert failure.value.status == 400


def test_shared_vocabulary_counts_toward_parameter_budget() -> None:
    large_vocabulary = "".join(chr(0x1000 + index) for index in range(110000))
    with pytest.raises(APIError, match="50M"):
        validate_train_request(
            small_request(tokenizerCorpusText=large_vocabulary, dModel=512, nHeads=8),
            ["cpu"],
            default_corpus="研究员甲乙丙丁" * 100,
        )


def test_http_accepts_two_utf8_corpora_above_old_limit(
    api: tuple[str, DashboardManager],
) -> None:
    base, manager = api
    # Invalid maxSteps prevents launching a job while exercising the real
    # HTTP parser with 2.4 MB of UTF-8 Chinese content, above its former cap.
    status, error = request(
        base,
        "/api/runs",
        small_request(
            corpusText="中" * 400000,
            tokenizerCorpusText="文" * 400000,
            maxSteps=0,
        ),
    )
    assert status == 400 and "maxSteps" in error["error"]
    assert not manager.runs
    status, error = request(
        base,
        "/api/runs",
        {},
        headers={"Content-Length": str(MAX_BODY_BYTES + 1)},
    )
    assert status == 413 and "16 MiB" in error["error"]


def test_loopback_and_json_boundaries(api: tuple[str, DashboardManager]) -> None:
    base, manager = api
    status, body = request(base, "/api/health")
    assert status == 200 and body["status"] == "ok"
    assert "cpu" in body["devices"] and body["activeRunId"] is None
    assert (
        request(base, "/api/health", headers={"Origin": "http://localhost:5180"})[0]
        == 200
    )
    assert (
        request(base, "/api/health", headers={"Origin": "https://evil.example"})[0]
        == 403
    )
    assert request(base, "/api/health", headers={"Host": "evil.example"})[0] == 403
    assert request(base, "/api/runs", {"checkpoint": "/tmp/untrusted.pt"})[0] == 400
    assert request(base, "/api/not-found")[0] == 404
    assert not manager.runs
    with pytest.raises(ValueError, match="loopback"):
        create_server("0.0.0.0", 0, manager)


def test_real_cpu_training_sse_resume_and_generation(
    api: tuple[str, DashboardManager],
) -> None:
    base, manager = api
    reference = "研究员甲乙丙丁天地" * 100
    corpus_source = "本地公开测试语料（CPU 集成验证）"
    status, body = request(
        base,
        "/api/runs",
        small_request(
            corpusText="研究员甲乙丙丁" * 100,
            tokenizerCorpusText=reference,
            corpusSource=corpus_source,
        ),
    )
    assert status == 202
    run_id = body["run"]["id"]
    assert request(base, "/api/runs", small_request())[0] == 409
    events = stream(base, run_id)
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))
    assert {event["type"] for event in events} >= {
        "run_start",
        "train",
        "validation",
        "sample",
        "run_end",
        "status",
    }
    assert events[-1]["type"] == "status"
    assert events[-1]["data"]["status"] == "completed"
    status, detail = request(base, f"/api/runs/{run_id}")
    assert status == 200
    summary = detail["run"]
    assert summary["step"] == 4 and summary["maxSteps"] == 4
    assert summary["status"] == "completed" and summary["hasCheckpoint"]
    assert summary["parameters"] == 9248 and summary["device"] == "cpu"
    assert summary["config"]["tokenizerCorpusText"] == reference
    assert summary["config"]["corpusSource"] == corpus_source
    tokenizer_file = manager.runs_root / run_id / "tokenizer.json"
    assert len(json.loads(tokenizer_file.read_text("utf-8"))["tokens"]) == 12
    assert detail["events"] == events
    assert manager.health()["activeRunId"] is None

    # Browser reconnect retains its original ?after= but updates Last-Event-ID.
    resumed = stream(base, run_id, after=1, last_event_id=events[-3]["sequence"])
    assert resumed == events[-2:]
    for suffix, headers in (
        ("?after=-1", {}),
        ("?after=broken", {}),
        ("?after=0", {"Last-Event-ID": "broken"}),
        ("?after=0", {"Last-Event-ID": "-1"}),
    ):
        assert (
            request(base, f"/api/runs/{run_id}/events{suffix}", headers=headers)[0]
            == 400
        )

    # Default topK=20 also works with the 12-token shared reference vocabulary.
    generation = {"prompt": "研究员", "maxNewTokens": 4, "seed": 42}
    status, generated = request(base, f"/api/runs/{run_id}/generate", generation)
    assert status == 200, generated
    assert generated["checkpoint"] == "latest" and generated["step"] == 4
    assert generated["result"]["text"].startswith("研究员")
    assert 1 <= len(generated["result"]["new_token_ids"]) <= 4
    assert request(base, f"/api/runs/{run_id}/generate", generation)[1] == generated
    assert (
        request(base, f"/api/runs/{run_id}/generate", {"checkpoint": "/tmp/x.pt"})[0]
        == 400
    )
    assert (
        request(base, f"/api/runs/{run_id}/generate", {"path": "/tmp/x.pt"})[0] == 400
    )

    assert manager.generation_lock.acquire(blocking=False)
    try:
        assert request(base, f"/api/runs/{run_id}/generate", generation)[0] == 409
    finally:
        manager.generation_lock.release()
    latest = manager.runs_root / run_id / "checkpoints" / "latest.pt"
    latest.unlink()
    status, fallback = request(base, f"/api/runs/{run_id}/generate", generation)
    assert status == 200 and fallback["checkpoint"] == "best"
    assert fallback["step"] == summary["bestStep"]

    restored = DashboardManager(manager.runs_root)
    try:
        assert restored.detail(run_id)["run"]["status"] == "completed"
        assert restored.detail(run_id)["run"]["config"]["corpusSource"] == corpus_source
        assert (
            restored.detail(run_id)["run"]["config"]["tokenizerCorpusText"] == reference
        )
        assert restored.detail(run_id)["events"] == events
    finally:
        restored.close()


def test_stop_preserves_real_checkpoint_and_durable_terminal_event(
    api: tuple[str, DashboardManager],
) -> None:
    base, manager = api
    status, body = request(
        base, "/api/runs", small_request(maxSteps=10000, evalInterval=100)
    )
    assert status == 202
    run_id = body["run"]["id"]
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        with manager.condition:
            if manager.runs[run_id]["step"] >= 1:
                break
            manager.condition.wait(timeout=0.05)
    assert manager.runs[run_id]["step"] >= 1
    assert request(base, f"/api/runs/{run_id}/stop", {})[0] == 200
    events = stream(base, run_id)
    run_end = next(event["data"] for event in events if event["type"] == "run_end")
    assert run_end["stopped"] is True
    assert events[-1]["data"]["status"] == "stopped"
    assert 1 <= run_end["step"] < 10000
    status, generated = request(
        base, f"/api/runs/{run_id}/generate", {"prompt": "研究员", "maxNewTokens": 2}
    )
    assert status == 200, generated
    assert generated["step"] == run_end["step"]
    manager.close()
    assert not manager.processes and not manager.collectors
    metadata = json.loads(
        (manager.runs_root / run_id / "metadata.json").read_text("utf-8")
    )
    assert metadata["status"] == "stopped"


def test_shutdown_drains_worker_and_recovery_marks_abandoned_run(
    tmp_path: Path,
) -> None:
    manager = DashboardManager(tmp_path / "runs")
    run = manager.create(small_request(maxSteps=10000, evalInterval=100))
    manager.close()
    assert not manager.processes and not manager.collectors
    metadata_file = manager.runs_root / run["id"] / "metadata.json"
    metadata = json.loads(metadata_file.read_text("utf-8"))
    assert metadata["status"] == "stopped"
    journal = (metadata_file.parent / "events.jsonl").read_text("utf-8").splitlines()
    assert json.loads(journal[-1])["data"]["status"] == "stopped"

    metadata["status"] = "running"
    atomic_json(metadata_file, metadata)
    # If a crash lands between journal and metadata replace, the committed
    # terminal journal entry wins over stale active metadata.
    recovered = DashboardManager(manager.runs_root)
    try:
        assert recovered.detail(run["id"])["run"]["status"] == "stopped"
    finally:
        recovered.close()

    atomic_json(metadata_file, metadata)
    (metadata_file.parent / "events.jsonl").write_text(
        "\n".join(journal[:-1]) + "\n", encoding="utf-8"
    )
    restored = DashboardManager(manager.runs_root)
    try:
        detail = restored.detail(run["id"])
        assert detail["run"]["status"] == "failed"
        assert "已中断" in detail["run"]["error"]
        assert restored.health()["activeRunId"] is None
    finally:
        restored.close()
