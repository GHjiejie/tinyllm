from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from tinyllm import dashboard_worker
from tinyllm.checkpoint import load_checkpoint
from tinyllm.runtime import set_seed
from tinyllm.tokenizer import Tokenizer, load_tokenizer
from tinyllm.tokenizer.train import train_tokenizer
from tinyllm.train import train_experiment


def _write_config(root: Path, name: str) -> Path:
    corpus = root / "corpus.txt"
    corpus.write_text(
        "研究员学习模型训练，注意力连接上下文。abcdefghijklmnopqrstuvwxyz\n" * 12,
        encoding="utf-8",
    )
    run_dir = root / name
    run_dir.mkdir()
    payload = {
        "name": name,
        "seed": 123,
        "data": {
            "train_files": [str(corpus)],
            "validation_fraction": 0.2,
            "cache_enabled": True,
            "cache_dir": str(run_dir / "cache"),
        },
        "tokenizer": {"type": "char", "path": str(run_dir / "tokenizer.json")},
        "model": {
            "type": "gpt",
            "context_length": 4,
            "n_layers": 1,
            "d_model": 8,
            "n_heads": 2,
            "d_ff": 16,
            "dropout": 0.3,
        },
        "training": {
            "batch_size": 2,
            "max_steps": 4,
            "learning_rate": 0.01,
            "min_learning_rate": 0.001,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "lr_schedule": "cosine",
            "warmup_steps": 1,
            "eval_interval": 2,
            "eval_batches": 1,
            "log_interval": 1,
            "checkpoint_interval": 100,
            "checkpoint_dir": str(run_dir / "checkpoints"),
            "log_path": str(run_dir / "metrics.jsonl"),
            "device": "cpu",
        },
    }
    config_path = run_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "request.json").write_text(
        json.dumps({"previewPrompt": "研究员", "previewTokens": 3, "seed": 77}),
        encoding="utf-8",
    )
    return config_path


def _assert_equal(left: Any, right: Any) -> None:
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for left_item, right_item in zip(left, right, strict=True):
            _assert_equal(left_item, right_item)
    else:
        assert left == right


def _events(config: Path) -> list[dict[str, Any]]:
    path = config.parent / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_live_previews_leave_dropout_training_trajectory_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline_config = _write_config(tmp_path, "baseline")
    preview_config = _write_config(tmp_path, "preview")
    train_tokenizer(baseline_config)
    baseline_path = train_experiment(baseline_config)
    capsys.readouterr()

    preview_path = dashboard_worker.run_worker(preview_config.parent)
    emitted = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    samples = [event for event in emitted if event["event"] == "sample"]
    assert [sample["step"] for sample in samples] == [1, 2, 4]
    assert all(sample["prompt"] == "研究员" for sample in samples)
    assert all(1 <= sample["new_token_count"] <= 3 for sample in samples)
    assert all(sample["used_kv_cache"] for sample in samples)
    assert all(sample["cache_bytes"] > 0 for sample in samples)
    assert emitted[0]["event"] == "run_start"
    assert emitted[-1]["event"] == "run_end"
    assert emitted[-1]["stopped"] is False
    for sample in samples:
        index = emitted.index(sample)
        assert emitted[index - 1]["event"] == "validation"
        assert emitted[index - 1]["step"] == sample["step"]

    baseline = load_checkpoint(baseline_path)
    preview = load_checkpoint(preview_path)
    for field in (
        "model_state",
        "optimizer_state",
        "python_random_state",
        "torch_random_state",
        "cuda_random_state",
        "mps_random_state",
        "train_batcher_rng_state",
        "tokens_seen",
    ):
        _assert_equal(baseline[field], preview[field])
    for event_name in ("train", "validation"):
        baseline_losses = [
            event["loss"]
            for event in _events(baseline_config)
            if event["event"] == event_name
        ]
        preview_losses = [
            event["loss"]
            for event in _events(preview_config)
            if event["event"] == event_name
        ]
        assert baseline_losses == preview_losses


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_preview_restores_every_rng_and_mode_even_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    char_tokenizer: Tokenizer,
    training: bool,
    fails: bool,
) -> None:
    model = torch.nn.Linear(2, 2).train(training)
    observed: dict[str, Any] = {}

    def fake_generation(*args: Any, **kwargs: Any) -> SimpleNamespace:
        observed.update(kwargs)
        set_seed(999)
        model.eval()
        if fails:
            raise RuntimeError("preview failed after changing random state")
        return SimpleNamespace(
            text="研究员学",
            new_text="学",
            new_token_ids=[1],
            used_kv_cache=True,
            peak_kv_cache_bytes=32,
        )

    monkeypatch.setattr(dashboard_worker, "generate_tokens", fake_generation)
    preview = dashboard_worker.make_preview_callback(
        context_length=4,
        prompt="研究员",
        preview_tokens=3,
        seed=77,
        stop_requested=lambda: False,
    )
    before = dashboard_worker._random_state()
    preview(model, char_tokenizer, 2)
    _assert_equal(before, dashboard_worker._random_state())
    assert model.training is training
    assert observed["device"] == next(model.parameters()).device
    assert observed["temperature"] == 0.8
    assert observed["top_k"] == min(20, char_tokenizer.vocab_size)
    assert observed["top_p"] == 0.95
    assert observed["seed"] == 77
    event = json.loads(capsys.readouterr().out)
    assert event["event"] == ("sample_error" if fails else "sample")
    assert event["step"] == 2


def test_stop_request_finishes_current_step_and_persists_latest(tmp_path: Path) -> None:
    config = _write_config(tmp_path, "stopped")
    stop_path = config.parent / "STOP"
    train_tokenizer(config)

    def stop_after_validation(
        model: torch.nn.Module, tokenizer: Tokenizer, step: int
    ) -> None:
        assert model.training
        assert tokenizer.vocab_size > 0
        assert (config.parent / "checkpoints" / "best.pt").exists()
        if step == 2:
            stop_path.touch()

    checkpoint_path = train_experiment(
        config,
        stop_requested=stop_path.exists,
        on_validation=stop_after_validation,
    )
    checkpoint = load_checkpoint(checkpoint_path)
    assert checkpoint["step"] == 2
    assert checkpoint["tokens_seen"] == 2 * 2 * 4
    events = _events(config)
    assert [event["step"] for event in events if event["event"] == "train"] == [1, 2]
    assert events[-1]["event"] == "run_end"
    assert events[-1]["stopped"] is True
    assert events[-1]["checkpoint"] == str(checkpoint_path)

    resumed = train_experiment(config, resume=checkpoint_path)
    assert load_checkpoint(resumed)["step"] == 4
    assert _events(config)[-1]["stopped"] is False


def test_worker_stop_before_first_step_saves_initial_state_without_previews(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path, "already-stopped")
    (config.parent / "STOP").touch()
    path = dashboard_worker.run_worker(config.parent)
    checkpoint = load_checkpoint(path)
    assert checkpoint["step"] == 0
    assert checkpoint["tokens_seen"] == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events] == ["run_start", "run_end"]
    assert events[-1]["stopped"] is True


def test_preview_skips_generation_after_stop_request(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    char_tokenizer: Tokenizer,
) -> None:
    def fail_if_called(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("A stopped worker must not generate a new preview")

    monkeypatch.setattr(dashboard_worker, "generate_tokens", fail_if_called)
    preview = dashboard_worker.make_preview_callback(
        context_length=4,
        prompt="研究员",
        preview_tokens=3,
        seed=77,
        stop_requested=lambda: True,
    )
    preview(torch.nn.Linear(2, 2), char_tokenizer, 1)
    assert capsys.readouterr().out == ""


def test_worker_cli_failure_is_json_and_exits_nonzero(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tinyllm.dashboard_worker", "--run-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    event = json.loads(result.stdout)
    assert event["event"] == "worker_error"
    assert event["message"]


def test_reference_corpus_shares_tokenizer_without_training_on_reference_validation(
    tmp_path: Path,
) -> None:
    reference_alphabet = (
        "研究员学习模型训练，注意力连接上下文。abcdefghijklmnopqrstuvwxyz独\n"
    )
    reference_train = (reference_alphabet * 30)[:900]
    reference = reference_train + "龘" * 100
    configs = [_write_config(tmp_path, name) for name in ("small", "large")]
    corpora = ["研究员学习模型训练。\n" * 20, reference_alphabet[:-2] * 30]
    checkpoints = []
    for config_path, corpus in zip(configs, corpora, strict=True):
        corpus_path = config_path.parent / "actual-corpus.txt"
        corpus_path.write_text(corpus, encoding="utf-8")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["data"]["train_files"] = [str(corpus_path)]
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        request_path = config_path.parent / "request.json"
        request = json.loads(request_path.read_text(encoding="utf-8"))
        request["tokenizerCorpusText"] = reference
        request_path.write_text(json.dumps(request), encoding="utf-8")
        checkpoint = load_checkpoint(dashboard_worker.run_worker(config_path.parent))
        checkpoints.append(checkpoint)
        tokenizer = load_tokenizer(config_path.parent / "tokenizer.json")
        assert tokenizer.encode("独") != [tokenizer.unk_id]
        assert tokenizer.encode("龘") == [tokenizer.unk_id]
        assert set(tokenizer.to_dict()["tokens"][3:]) == set(reference_train)
        assert checkpoint["config"]["data"]["train_files"] == (str(corpus_path),)
        assert not list(config_path.parent.glob(".tokenizer-reference-*"))
    assert (
        checkpoints[0]["tokenizer_fingerprint"]
        == checkpoints[1]["tokenizer_fingerprint"]
    )
    assert checkpoints[0]["data_fingerprint"] != checkpoints[1]["data_fingerprint"]
    assert (
        checkpoints[0]["extra_state"]["parameters"]["total"]
        == checkpoints[1]["extra_state"]["parameters"]["total"]
    )


def test_reference_corpus_normalizes_newlines_before_90_percent_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_config(tmp_path, "reference-newlines")
    request_path = config.parent / "request.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["tokenizerCorpusText"] = "甲\r\n" * 90 + "龘" * 20
    request_path.write_text(json.dumps(request), encoding="utf-8")
    monkeypatch.setattr(
        dashboard_worker, "train_experiment", lambda *args, **kwargs: config
    )
    dashboard_worker.run_worker(config.parent)
    tokenizer = load_tokenizer(config.parent / "tokenizer.json")
    assert set(tokenizer.to_dict()["tokens"][3:]) == {"甲", "\n"}
    assert tokenizer.encode("龘") == [tokenizer.unk_id]


@pytest.mark.parametrize(
    "reference",
    ["", "a", 123, True, "a" * 2_000_001],
    ids=["empty", "too-short", "number", "boolean", "too-large"],
)
def test_worker_rejects_invalid_reference_corpus(
    tmp_path: Path, reference: Any
) -> None:
    config = _write_config(tmp_path, "bad-reference")
    request_path = config.parent / "request.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["tokenizerCorpusText"] = reference
    request_path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizerCorpusText"):
        dashboard_worker.run_worker(config.parent)
    assert not (config.parent / "tokenizer.json").exists()
