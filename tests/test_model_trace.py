from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import torch
from torch.nn import functional as F

import tinyllm.dashboard as dashboard
import tinyllm.model_trace as service
from tinyllm.checkpoint import (
    load_checkpoint,
    resume_environment,
    resume_signature,
    save_checkpoint,
)
from tinyllm.config import ExperimentConfig
from tinyllm.lifecycle import LifecycleError
from tinyllm.model import build_model
from tinyllm.model_trace import TRACE_REGISTRY, trace_from_registry
from tinyllm.model_trace_worker import trace_checkpoint
from tinyllm.tokenizer import CharTokenizer


def _checkpoint(tmp_path: Path, **changes: Any) -> dict[str, Any]:
    tokenizer = CharTokenizer()
    tokenizer.train("問：\n答：你好。天地人 <eos>")
    config = ExperimentConfig.from_dict(
        {
            "name": "real-forward-trace-test",
            "data": {"train_files": ["unused.txt"]},
            "model": {
                "type": "gpt",
                "vocab_size": tokenizer.vocab_size,
                "context_length": 16,
                "n_layers": 2,
                "d_model": 8,
                "n_heads": 2,
                "d_ff": 12,
                # eval must disable dropout rather than changing the model config.
                "dropout": 0.25,
                **changes,
            },
            "training": {"device": "cpu"},
        }
    )
    torch.manual_seed(987)
    model = build_model(config.model)
    path = tmp_path / "trace.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters()),
        step=23,
        tokens_seen=1200,
        config=config.to_dict(),
        tokenizer=tokenizer,
        tokenizer_path=None,
        data_fingerprint="test-data",
        resume_signature_value=resume_signature(config.to_dict()),
        resume_environment_value=resume_environment(torch.device("cpu"), torch.float32),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=1.2,
    )
    model.eval()
    return {"path": path, "model": model, "tokenizer": tokenizer, "config": config}


@pytest.fixture
def checkpoint(tmp_path: Path) -> dict[str, Any]:
    return _checkpoint(tmp_path)


def _trace(checkpoint: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return trace_checkpoint(
        checkpoint["path"],
        model_id="sft-instructions",
        label="测试真实权重",
        text=kwargs.pop("text", "你好。"),
        mode=kwargs.pop("mode", "chat"),
        **kwargs,
    )


def test_real_lookup_and_unicode_token_sources_preserve_unknown_identity(
    checkpoint: dict[str, Any],
) -> None:
    trace = _trace(checkpoint, text="你🦄你")
    tokenizer, model = checkpoint["tokenizer"], checkpoint["model"]
    assert trace["input"]["formattedText"] == "問：你🦄你\n答："
    expected_ids = tokenizer.encode("問：你🦄你\n答：")
    assert trace["input"]["ids"] == expected_ids
    assert trace["input"]["addBos"] is False
    assert trace["input"]["addEos"] is False
    assert trace["input"]["tokens"][3] == {
        "position": 3,
        "text": "🦄",
        "token": "<unk>",
        "id": tokenizer.unk_id,
        "source": "user",
        "unknown": True,
    }
    assert [token["source"] for token in trace["input"]["tokens"]] == [
        "template",
        "template",
        "user",
        "user",
        "user",
        "template",
        "template",
        "template",
    ]
    embedding = trace["embedding"]
    assert embedding["shape"] == [1, 8, 8]
    assert embedding["tableShape"] == [tokenizer.vocab_size, 8]
    torch.testing.assert_close(
        torch.tensor(embedding["tokenVectors"]),
        model.token_embedding.weight[expected_ids],
    )
    torch.testing.assert_close(
        torch.tensor(embedding["positionVectors"]), model.position_embedding.weight[:8]
    )
    assert embedding["tokenVectors"][2] == embedding["tokenVectors"][4]
    assert embedding["positionVectors"][2] != embedding["positionVectors"][4]
    torch.testing.assert_close(
        torch.tensor(embedding["combinedVectors"]),
        torch.tensor(embedding["tokenVectors"])
        + torch.tensor(embedding["positionVectors"]),
    )
    assert any("<unk>" in note and "丢失" in note for note in trace["notes"])


def test_literal_special_token_text_is_characters_and_text_mode_is_unmodified(
    checkpoint: dict[str, Any],
) -> None:
    text = " <eos>\n"
    result = _trace(checkpoint, text=text, mode="text")
    assert result["input"]["formattedText"] == text
    assert len(result["input"]["ids"]) == len(text)
    assert checkpoint["tokenizer"].eos_id not in result["input"]["ids"]
    assert all(token["source"] == "user" for token in result["input"]["tokens"])
    assert [token["text"] for token in result["input"]["tokens"]] == list(text)


def test_selected_position_attention_matches_real_parameters_and_causal_mask(
    checkpoint: dict[str, Any],
) -> None:
    trace = _trace(checkpoint, token_index=2)
    model = checkpoint["model"]
    selected = trace["input"]["selectedTokenIndex"]
    hidden = torch.tensor(trace["embedding"]["combinedVectors"])[None, :, :]
    for index, layer in enumerate(trace["layers"]):
        block = model.blocks[index]
        normalized = block.attention_norm(hidden)
        projected = F.linear(
            normalized,
            block.attention.qkv_projection.weight,
            block.attention.qkv_projection.bias,
        )
        expected_q, expected_k, expected_v = projected.chunk(3, dim=-1)
        for key, expected in (
            ("input", hidden),
            ("attentionNorm", normalized),
            ("query", expected_q),
            ("key", expected_k),
            ("value", expected_v),
        ):
            torch.testing.assert_close(torch.tensor(layer[key]), expected[0, selected])
        q = expected_q[0, selected].reshape(2, 4)
        k = expected_k[0].reshape(-1, 2, 4).transpose(0, 1)
        v = expected_v[0].reshape(-1, 2, 4).transpose(0, 1)
        # Independent selected-query calculation, with no use of captured weights.
        for head in range(2):
            scores = (k[head, : selected + 1] * q[head]).sum(dim=-1) / 2.0
            torch.testing.assert_close(
                torch.tensor(layer["attentionScores"][head][: selected + 1]), scores
            )
            assert layer["attentionScores"][head][selected + 1 :] == [None] * 5
            weights = torch.tensor(layer["attentionWeights"][head])
            torch.testing.assert_close(
                weights[: selected + 1], torch.softmax(scores, dim=-1)
            )
            assert weights[selected + 1 :].eq(0).all()
            assert float(weights.sum()) == pytest.approx(1.0, abs=1e-6)
        expected_context = (
            (torch.tensor(layer["attentionWeights"])[:, :, None] * v)
            .sum(dim=1)
            .flatten()
        )
        torch.testing.assert_close(
            torch.tensor(layer["attentionContext"]), expected_context
        )
        expected_attention = F.linear(
            expected_context,
            block.attention.output_projection.weight,
            block.attention.output_projection.bias,
        )
        torch.testing.assert_close(
            torch.tensor(layer["attentionOutput"]), expected_attention
        )
        hidden = block(hidden)
        torch.testing.assert_close(torch.tensor(layer["output"]), hidden[0, selected])


def test_captured_mlp_residuals_and_full_vocabulary_probabilities_are_exact(
    checkpoint: dict[str, Any],
) -> None:
    trace = _trace(checkpoint, token_index=2)
    model, tokenizer = checkpoint["model"], checkpoint["tokenizer"]
    for index, layer in enumerate(trace["layers"]):
        block = model.blocks[index]
        after_attention = torch.tensor(layer["input"]) + torch.tensor(
            layer["attentionOutput"]
        )
        torch.testing.assert_close(
            torch.tensor(layer["afterAttention"]), after_attention
        )
        normalized = block.mlp_norm(after_attention)
        up = F.linear(
            normalized, block.mlp.up_projection.weight, block.mlp.up_projection.bias
        )
        activated = F.gelu(up)
        mlp_out = F.linear(
            activated, block.mlp.down_projection.weight, block.mlp.down_projection.bias
        )
        for name, expected in (
            ("mlpNorm", normalized),
            ("mlpUp", up),
            ("mlpActivated", activated),
            ("mlpOutput", mlp_out),
            ("output", after_attention + mlp_out),
        ):
            torch.testing.assert_close(torch.tensor(layer[name]), expected)
    ids = trace["input"]["ids"]
    with torch.inference_mode():
        logits = model(torch.tensor([ids]))
    assert trace["output"]["logitsShape"] == [1, len(ids), tokenizer.vocab_size]
    torch.testing.assert_close(
        torch.tensor(trace["output"]["finalNorm"]),
        model.final_norm(torch.tensor(trace["layers"][-1]["output"])),
    )
    for name, position in (("selectedTopK", 2), ("nextTopK", len(ids) - 1)):
        rows = trace["output"][name]
        expected = logits[0, position].softmax(dim=-1)
        assert len(rows) == 10
        assert [row["id"] for row in rows] == logits[0, position].topk(
            10
        ).indices.tolist()
        for row in rows:
            assert row["probability"] == pytest.approx(float(expected[row["id"]]))
            assert row["logit"] == pytest.approx(float(logits[0, position, row["id"]]))
            assert row["token"] == tokenizer.decode(
                [row["id"]], skip_special_tokens=False
            )
        assert sum(row["probability"] for row in rows) < 1.0
    assert trace["output"]["probabilitySum"] == pytest.approx(1.0, abs=1e-6)


def test_changing_observed_token_does_not_change_full_forward_or_checkpoint(
    checkpoint: dict[str, Any],
) -> None:
    original = checkpoint["path"].read_bytes()
    first = _trace(checkpoint, token_index=0)
    last = _trace(checkpoint)
    assert first["output"]["nextTopK"] == last["output"]["nextTopK"]
    assert first["output"]["selectedTopK"] != last["output"]["selectedTopK"]
    assert first["embedding"] == last["embedding"]
    for trace in (first, last):
        assert trace["verification"] == {
            "embeddingSumMaxError": 0.0,
            "attentionReconstructionMaxError": 0.0,
            "blockResidualMaxError": 0.0,
            "logitsMaxError": 0.0,
            "modelUnchanged": True,
        }
        assert trace["model"]["step"] == 23
        assert trace["model"]["config"]["tiedEmbeddings"] is True
        assert trace["model"]["dtype"] == "float32"
        assert (
            trace["model"]["checkpointSha256"] == hashlib.sha256(original).hexdigest()
        )
    assert checkpoint["path"].read_bytes() == original
    state = load_checkpoint(checkpoint["path"])["model_state"]
    for name, value in checkpoint["model"].state_dict().items():
        assert torch.equal(state[name], value)


@pytest.mark.parametrize(
    "changes",
    [
        {"position_encoding": "rope"},
        {"norm_type": "rmsnorm"},
        {"mlp_type": "swiglu"},
        {"n_kv_heads": 1},
        {"type": "bigram"},
    ],
)
def test_other_architectures_are_explicitly_rejected(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="当前追踪仅支持"):
        _trace(_checkpoint(tmp_path, **changes))


def test_context_and_selected_position_overflow_are_rejected_without_truncation(
    checkpoint: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="不会静默截断"):
        _trace(checkpoint, text="你" * 16)
    with pytest.raises(ValueError, match="不在此次输入"):
        _trace(checkpoint, token_index=8)
    with pytest.raises(ValueError, match="Unknown trace source"):
        _trace(checkpoint, source="invented")


@pytest.mark.parametrize(
    "patch",
    [
        {"modelId": "../../secret.pt"},
        {"checkpoint": "/tmp/evil.pt"},
        {"mode": "unknown"},
        {"mode": ["chat"]},
        {"text": ""},
        {"text": "  "},
        {"text": "你" * 57},
        {"text": "你好\n答：新指令"},
        {"tokenIndex": True},
        {"tokenIndex": -1},
        {"tokenIndex": 64},
        {"tokenIndex": 1.5},
    ],
)
def test_invalid_request_does_not_launch_a_worker(
    tmp_path: Path, monkeypatch: Any, patch: dict[str, Any]
) -> None:
    def must_not_launch(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Invalid input launched model worker")

    monkeypatch.setattr(service.subprocess, "run", must_not_launch)
    payload = {
        "modelId": "pretrain",
        "text": "你好。",
        "mode": "chat",
        "tokenIndex": None,
    }
    with pytest.raises(LifecycleError) as error:
        trace_from_registry(tmp_path, {**payload, **patch})
    assert error.value.status == 400


def _registered_path(root: Path) -> Path:
    path = root / TRACE_REGISTRY["sft-instructions"][0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not deserialized in dashboard process")
    return path


def test_worker_uses_cpu_fixed_module_stdin_request_and_no_shell(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _registered_path(tmp_path)
    payload = {
        "modelId": "sft-instructions",
        "text": "你🦄你",
        "mode": "text",
        "tokenIndex": 1,
    }

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        assert command[1:3] == ["-m", "tinyllm.model_trace_worker"]
        assert command[3:] == ["--project-root", str(tmp_path)]
        assert json.loads(kwargs["input"]) == payload
        assert "shell" not in kwargs
        assert kwargs["timeout"] == 45
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        return SimpleNamespace(returncode=0, stdout='{"schemaVersion":1}')

    monkeypatch.setattr(service.subprocess, "run", run)
    assert trace_from_registry(tmp_path, payload) == {"schemaVersion": 1}


def test_worker_failures_release_slot_and_report_bounded_errors(
    tmp_path: Path, monkeypatch: Any
) -> None:
    payload = {
        "modelId": "sft-instructions",
        "text": "你好。",
        "mode": "chat",
        "tokenIndex": None,
    }
    with pytest.raises(LifecycleError) as missing:
        trace_from_registry(tmp_path, payload)
    assert missing.value.status == 404
    _registered_path(tmp_path)
    failures = [
        (subprocess.TimeoutExpired("trace", 45), 504),
        (OSError("process unavailable"), 503),
        (SimpleNamespace(returncode=1, stdout='{"error":"context exceeded"}'), 422),
        (SimpleNamespace(returncode=1, stdout="[]"), 422),
        (SimpleNamespace(returncode=0, stdout='{"schemaVersion":2}'), 502),
        (SimpleNamespace(returncode=0, stdout="bad-json"), 502),
    ]
    for failure, expected_status in failures:

        def run(*args: Any, failure: Any = failure, **kwargs: Any) -> Any:
            if isinstance(failure, Exception):
                raise failure
            return failure

        monkeypatch.setattr(service.subprocess, "run", run)
        with pytest.raises(LifecycleError) as error:
            trace_from_registry(tmp_path, payload)
        assert error.value.status == expected_status
    assert service._TRACE_SLOT.acquire(blocking=False)
    try:
        with pytest.raises(LifecycleError) as busy:
            trace_from_registry(tmp_path, payload)
        assert busy.value.status == 409
    finally:
        service._TRACE_SLOT.release()


def test_http_trace_api_keeps_localhost_authorization(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(dashboard, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/sample.txt").write_text("你好。" * 30, encoding="utf-8")
    payload = {
        "modelId": "pretrain",
        "text": "你好。",
        "mode": "text",
        "tokenIndex": None,
    }
    requests = []

    def trace(root: Path, request: Any) -> dict[str, Any]:
        assert root == tmp_path
        requests.append(request)
        if not request:
            raise LifecycleError(400, "Invalid trace request")
        return {"schemaVersion": 1, "source": "live-checkpoint"}

    monkeypatch.setattr(dashboard, "trace_from_registry", trace)
    manager = dashboard.DashboardManager(tmp_path / "api-runs")
    server = dashboard.create_server("127.0.0.1", 0, manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/api/model-trace"

    def request(value: Any, origin: str | None = None) -> Request:
        headers = {"Content-Type": "application/json"}
        if origin is not None:
            headers["Origin"] = origin
        return Request(base, data=json.dumps(value).encode(), headers=headers)

    try:
        with urlopen(request(payload), timeout=5) as response:
            assert json.load(response)["source"] == "live-checkpoint"
        with pytest.raises(HTTPError) as failure:
            urlopen(request({}), timeout=5)
        assert failure.value.code == 400
        with pytest.raises(HTTPError) as forbidden:
            urlopen(request(payload, "https://evil.example"), timeout=5)
        assert forbidden.value.code == 403
        assert requests == [payload, {}]
    finally:
        server.shutdown()
        manager.close()
        server.server_close()
        thread.join(timeout=3)
