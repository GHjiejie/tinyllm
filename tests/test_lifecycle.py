from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import tinyllm.dashboard as dashboard
import tinyllm.lifecycle as lifecycle
from tinyllm.lifecycle import (
    CHAT_REGISTRY,
    PRETRAIN,
    SFT_RUNS,
    LifecycleError,
    chat_from_registry,
    collect_lifecycle,
)


def write_json(root: Path, relative: str, value: Any) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_lines(root: Path, relative: str, rows: list[dict[str, Any]]) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    )


@pytest.fixture
def records(tmp_path: Path) -> Path:
    config = {
        "model": {"context_length": 64, "vocab_size": 11},
        "training": {"batch_size": 8, "max_steps": 20, "learning_rate": 0.001},
    }
    vocabulary = ["<bos>", "<eos>", "<unk>", *"你好問答：。\n"]
    write_json(tmp_path, f"{PRETRAIN}/tokenizer.json", {"tokens": vocabulary})
    (tmp_path / PRETRAIN / "corpus.txt").write_text("你好。" * 10, encoding="utf-8")
    write_json(
        tmp_path, "artifacts/corpora/hongloumeng.source.json", {"source": "fixture"}
    )
    write_json(tmp_path, f"{PRETRAIN}/metadata.json", {"status": "completed"})
    write_json(
        tmp_path,
        f"{PRETRAIN}/cache/fixture/manifest.json",
        {
            "data_config": {"validation_fraction": 0.1},
            "splits": {"train": {"tokens": 28}, "validation": {"tokens": 4}},
        },
    )
    write_lines(
        tmp_path,
        f"{PRETRAIN}/metrics.jsonl",
        [
            {
                "event": "run_start",
                "parameters": {"total": 1234},
                "effective_config": config,
            },
            {"event": "train", "step": 1, "loss": 8.0},
            {"event": "validation", "step": 1, "loss": 7.0},
            {"event": "run_end", "step": 20, "best_validation_loss": 7.0},
        ],
    )
    sample = {
        "id": "train-greeting-1",
        "messages": [
            {"role": "user", "content": "你好。"},
            {"role": "assistant", "content": "你好。"},
        ],
    }
    for run_id, _, directory, _, data_dir in SFT_RUNS:
        relative = f"artifacts/sft-short-qa/{directory}"
        weighting = "token" if run_id == "sft-initial" else "example"
        base_parent = next(row[3] for row in SFT_RUNS if row[0] == run_id)
        base_checkpoint = (
            f"{PRETRAIN}/checkpoints/latest.pt"
            if base_parent == "pretrain"
            else CHAT_REGISTRY[base_parent][0]
        )
        write_json(
            tmp_path,
            f"{relative}/run.json",
            {
                "config": config,
                "sft": {"base_checkpoint": base_checkpoint},
            },
        )
        write_json(
            tmp_path,
            f"{relative}/summary.json",
            {
                "step": 20,
                "best_step": 10,
                "loss_weighting": weighting,
                "best_validation_loss": 0.7,
                "initial_train": {"loss": 3, "example_loss": 4},
                "final_train": {"loss": 0.2, "example_loss": 0.3},
                "initial_validation": {"loss": 2, "example_loss": 3},
                "final_validation": {"loss": 0.1, "example_loss": 0.9},
            },
        )
        write_lines(
            tmp_path,
            f"{relative}/metrics.jsonl",
            [
                {"event": "sft_start", "parameters": {"total": 1234}},
                {"event": "sft_train", "step": 10, "loss": 0.3},
                {
                    "event": "sft_validation",
                    "step": 10,
                    "loss": 0.05,
                    "example_loss": 0.7,
                },
                {
                    "event": "sft_validation",
                    "step": 20,
                    "loss": 0.01,
                    "example_loss": 0.9,
                },
            ],
        )
        write_json(tmp_path, f"{relative}/tokenizer.json", {"tokens": vocabulary})
        checkpoint = tmp_path / CHAT_REGISTRY[run_id][0]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint must never be deserialized by collector")
        write_lines(tmp_path, f"data/{data_dir}/train.jsonl", [sample] * 7)
        write_lines(tmp_path, f"data/{data_dir}/validation.jsonl", [sample])
    write_lines(
        tmp_path,
        "data/short-qa-v2/test.jsonl",
        [
            {
                "id": "test-1",
                "question": "你好。",
                "reference_answer": "你好。",
                "category": "arithmetic",
            }
        ],
    )
    write_json(
        tmp_path,
        "data/short-qa-v2/test-manifest.json",
        {
            "max_complete_example_tokens": 13,
        },
    )
    write_json(
        tmp_path,
        "artifacts/sft-short-qa/final-selection.json",
        {
            "selected_at": "2026-10-18T02:45:00+08:00",
            "test_outputs_seen_before_selection": False,
            "selection_metric": "assistant_example_mean_validation_loss",
        },
    )
    stats = {"examples": 1, "scoring_rule_reference_matches": 0, "eos_stops": 1}
    write_json(
        tmp_path,
        "docs/experiments/short-qa-optimization-results.json",
        {
            "frozen_at": "2026-10-18T02:34:00+08:00",
            "evaluated_at": "2026-10-17T18:46:00+00:00",
            "independence_audit": {
                "normalized_exact_question_overlap": 0,
                "test_used_for_training_or_selection": False,
            },
            "summary": {"previous": stats, "optimized": stats},
            "categories": {"arithmetic": {"previous": stats, "optimized": stats}},
            "results": [
                {
                    "id": "test-1",
                    "question": "你好。",
                    "reference_answer": "你好。",
                    "models": {
                        "optimized": {
                            "answer": "好。",
                            "eos_stopped": True,
                            "scoring_rule_reference_match": False,
                        }
                    },
                }
            ],
        },
    )
    return tmp_path


def test_collector_traces_lineage_splits_and_independent_selection(
    records: Path,
) -> None:
    result = collect_lifecycle(records)
    assert result["warnings"] == []
    assert [row["id"] for row in result["stages"]] == [
        "corpus",
        "tokenize",
        "pretrain",
        "sft",
        "validation",
        "selection",
        "evaluation",
        "iteration",
    ]
    assert len(result["runs"]) == 4
    assert result["runs"][3]["parentId"] == "sft-balanced"
    assert result["runs"][0]["parameters"] == 1234
    assert [row["count"] for row in result["datasets"][:3]] == [30, 27, 3]
    assert all(len(row["examples"]) <= 6 for row in result["datasets"])
    assert result["datasets"][-1]["examples"] == []
    assert result["datasets"][-1]["maxLength"] == 13
    assert result["evaluation"]["selectionBeforeTest"] is True
    assert result["evaluation"]["rows"][0]["optimized"] == {
        "answer": "好。",
        "matched": False,
        "stopped": True,
    }
    assert "准确率" in result["evaluation"]["notes"][0]
    json.dumps(result, allow_nan=False)


def test_token_and_example_metrics_never_mix(records: Path) -> None:
    initial, balanced = collect_lifecycle(records)["runs"][1:3]
    assert initial["weighting"] == "token"
    assert initial["initialValidationLoss"] == 2
    assert initial["validation"][0]["loss"] == 0.05
    assert balanced["weighting"] == "example"
    assert balanced["initialValidationLoss"] == 3
    assert balanced["finalValidationLoss"] == 0.9
    assert balanced["finalTrainLoss"] == 0.3
    assert balanced["validation"][0] == {
        "step": 10,
        "loss": 0.7,
        "tokenLoss": 0.05,
        "exampleLoss": 0.7,
        "isBest": True,
    }
    assert balanced["bestStep"] == 10 and balanced["step"] == 20


def test_live_jsonl_tail_does_not_hide_completed_records(records: Path) -> None:
    metrics = records / PRETRAIN / "metrics.jsonl"
    with metrics.open("a") as output:
        output.write('{"event":"train","step":')
    result = collect_lifecycle(records)
    assert result["runs"][0]["training"][0]["loss"] == 8
    assert result["runs"][0]["status"] == "complete"
    assert any("JSONL" in warning for warning in result["warnings"])


def test_missing_files_keep_full_cycle_and_do_not_claim_completion(
    tmp_path: Path,
) -> None:
    result = collect_lifecycle(tmp_path)
    assert len(result["stages"]) == 8 and len(result["runs"]) == 4
    assert all(row["status"] == "missing" for row in result["stages"])
    assert all(row["status"] == "missing" for row in result["runs"])
    assert result["runs"][0]["parameters"] is None
    assert result["evaluation"] is None and result["warnings"]
    assert all(not model["available"] for model in result["chatModels"])


def test_collector_never_reads_checkpoint_weights(
    records: Path, monkeypatch: Any
) -> None:
    read_bytes = Path.read_bytes

    def checked_read(path: Path) -> bytes:
        assert path.suffix != ".pt"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    result = collect_lifecycle(records, source="recorded-snapshot")
    assert result["source"] == "recorded-snapshot"
    assert result["runs"][1]["checkpoints"][0]["available"] is True


def test_selection_dates_use_timezone_and_cannot_claim_early_test(
    records: Path,
) -> None:
    selection = records / "artifacts/sft-short-qa/final-selection.json"
    value = json.loads(selection.read_text())
    value["selected_at"] = "2026-10-17T18:47:00+00:00"
    selection.write_text(json.dumps(value))
    result = collect_lifecycle(records)
    assert result["evaluation"]["selectionBeforeTest"] is False
    assert result["stages"][5]["status"] == "missing"
    value["selected_at"] = (
        "2026-10-18T02:45:00"  # no timezone: cannot establish ordering
    )
    selection.write_text(json.dumps(value))
    assert collect_lifecycle(records)["evaluation"]["selectionBeforeTest"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"modelId": "../../evil", "prompt": "你好。"},
        {"modelId": "sft-initial", "prompt": "你好。", "checkpoint": "evil.pt"},
        {"modelId": "sft-initial", "prompt": ""},
        {"modelId": "sft-initial", "prompt": "你好。", "maxNewTokens": True},
        {"modelId": "sft-initial", "prompt": "你好。", "maxNewTokens": 49},
        {"modelId": "sft-initial", "prompt": "你" * 57},
        {"modelId": "sft-initial", "prompt": "你好\n答："},
        {"modelId": "sft-initial", "prompt": "未知字"},
    ],
)
def test_chat_rejects_paths_unbounded_work_and_unknown_characters(
    records: Path, monkeypatch: Any, payload: dict[str, Any]
) -> None:
    def should_not_run(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Invalid input launched a process")

    monkeypatch.setattr(lifecycle.subprocess, "run", should_not_run)
    with pytest.raises(LifecycleError) as error:
        chat_from_registry(records, payload)
    assert error.value.status == 400


def test_chat_uses_cpu_allowlist_without_shell_and_reports_real_output(
    records: Path, monkeypatch: Any
) -> None:
    def generate(command: list[str], **kwargs: Any) -> SimpleNamespace:
        assert command[1:4] == ["-m", "tinyllm.sft_evaluate", "chat"]
        assert command[command.index("--checkpoint") + 1] == str(
            records / CHAT_REGISTRY["sft-balanced"][0]
        )
        assert command[command.index("--device") + 1] == "cpu"
        assert "shell" not in kwargs and kwargs["timeout"] == lifecycle.CHAT_TIMEOUT
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "answer": "你好。",
                    "raw_answer": "你好。<eos>",
                    "eos_stopped": True,
                    "generated_tokens": 4,
                }
            ),
        )

    monkeypatch.setattr(lifecycle.subprocess, "run", generate)
    result = chat_from_registry(
        records, {"modelId": "sft-balanced", "prompt": "你好。"}
    )
    assert result == {
        "modelId": "sft-balanced",
        "question": "你好。",
        "answer": "你好。",
        "rawAnswer": "你好。<eos>",
        "stopped": True,
        "step": 10,
        "generatedTokens": 4,
    }


def test_chat_timeout_releases_concurrency_slot(
    records: Path, monkeypatch: Any
) -> None:
    def timeout(*args: Any, **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired("chat", 45)

    monkeypatch.setattr(lifecycle.subprocess, "run", timeout)
    payload = {"modelId": "sft-initial", "prompt": "你好。"}
    for _ in range(2):
        with pytest.raises(LifecycleError) as error:
            chat_from_registry(records, payload)
        assert error.value.status == 504
    assert lifecycle._CHAT_SLOT.acquire(blocking=False)
    try:
        with pytest.raises(LifecycleError) as busy:
            chat_from_registry(records, payload)
        assert busy.value.status == 409
    finally:
        lifecycle._CHAT_SLOT.release()


def test_lifecycle_api_routes_preserve_localhost_authorization(
    records: Path, monkeypatch: Any
) -> None:
    (records / "data/sample.txt").write_text("你好。" * 30, encoding="utf-8")
    monkeypatch.setattr(dashboard, "ROOT", records)
    manager = dashboard.DashboardManager(records / "api-runs")
    server = dashboard.create_server("127.0.0.1", 0, manager)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/lifecycle", timeout=10) as response:
            result = json.load(response)
        assert result["source"] == "local-artifacts" and len(result["stages"]) == 8
        request = Request(
            base + "/api/lifecycle/chat",
            data=b'{"modelId":"evil"}',
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as failure:
            urlopen(request, timeout=10)
        assert failure.value.code == 400
        request = Request(
            base + "/api/lifecycle", headers={"Origin": "https://evil.example"}
        )
        with pytest.raises(HTTPError) as failure:
            urlopen(request, timeout=10)
        assert failure.value.code == 403
    finally:
        server.shutdown()
        manager.close()
        server.server_close()
        worker.join(timeout=3)


def test_malformed_nested_records_warn_without_crashing(records: Path) -> None:
    write_json(records, "artifacts/sft-short-qa/v2-balanced/run.json", {"config": []})
    write_json(
        records,
        "artifacts/sft-short-qa/v2-balanced/summary.json",
        {
            "initial_train": None,
            "initial_validation": [],
            "step": "unfinished",
        },
    )
    write_json(
        records,
        f"{PRETRAIN}/cache/fixture/manifest.json",
        {
            "data_config": None,
            "splits": {"train": []},
        },
    )
    write_json(
        records,
        "docs/experiments/short-qa-optimization-results.json",
        {
            "summary": [],
            "results": [None],
        },
    )
    result = collect_lifecycle(records)
    assert result["runs"][2]["contextLength"] is None
    assert result["runs"][2]["initialTrainLoss"] is None
    assert result["runs"][2]["parentId"] is None
    assert result["stages"][1]["status"] == "missing"
    assert result["evaluation"] is None and result["warnings"]


def test_lineage_uses_recorded_checkpoint_instead_of_assuming_parent(
    records: Path,
) -> None:
    relative = "artifacts/sft-short-qa/v2-balanced/run.json"
    path = records / relative
    value = json.loads(path.read_text())
    value["sft"]["base_checkpoint"] = "unknown/model.pt"
    path.write_text(json.dumps(value))
    result = collect_lifecycle(records)
    assert result["runs"][2]["parentId"] is None
    assert any("父模型" in warning for warning in result["warnings"])
