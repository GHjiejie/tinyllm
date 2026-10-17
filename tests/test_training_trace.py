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
import tinyllm.training_trace as service
from tinyllm.checkpoint import (
    load_checkpoint,
    resume_environment,
    resume_signature,
    save_checkpoint,
)
from tinyllm.config import ExperimentConfig
from tinyllm.generate import generate_tokens
from tinyllm.lifecycle import LifecycleError
from tinyllm.model import build_model
from tinyllm.model_trace import TRACE_REGISTRY
from tinyllm.sft_evaluate import _load_model
from tinyllm.tokenizer import CharTokenizer
from tinyllm.training_trace import (
    DEFAULT_TRAINING_REQUEST,
    training_trace_from_registry,
    validate_training_request,
)
from tinyllm.training_trace_worker import _capture_outcome, trace_training_checkpoint


@pytest.fixture
def checkpoint(tmp_path: Path) -> dict[str, Any]:
    tokenizer = CharTokenizer()
    tokenizer.train("問：\n答：你好。天地人")
    config = ExperimentConfig.from_dict(
        {
            "name": "actual-training-step-test",
            "data": {"train_files": ["unused.txt"]},
            "model": {
                "type": "gpt",
                "vocab_size": tokenizer.vocab_size,
                "context_length": 16,
                "n_layers": 2,
                "d_model": 8,
                "n_heads": 2,
                "d_ff": 12,
                "dropout": 0.25,
            },
            "training": {"device": "cpu"},
        }
    )
    torch.manual_seed(987)
    model = build_model(config.model)
    path = tmp_path / "training.pt"
    optimizer = torch.optim.AdamW(model.parameters())
    # Nonempty source optimizer state must not leak into this fresh experiment.
    optimizer.zero_grad()
    model(torch.tensor([tokenizer.encode("你好。")])).sum().backward()
    optimizer.step()
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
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
    return {"path": path, "tokenizer": tokenizer, "config": config}


def _trace(checkpoint: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return trace_training_checkpoint(
        checkpoint["path"],
        {**DEFAULT_TRAINING_REQUEST, **changes},
        label="真实微型测试模型",
    )


def _reference(checkpoint: dict[str, Any], steps: int = 1) -> list[dict[str, Any]]:
    """Independent full update trajectory, without any observational hooks."""
    model, tokenizer, _ = _load_model(
        load_checkpoint(checkpoint["path"]), torch.device("cpu")
    )
    prompt = "問：你好。\n答："
    prompt_ids, answer_ids = tokenizer.encode(prompt), tokenizer.encode("你好。")
    full = prompt_ids + answer_ids + [tokenizer.eos_id]
    inputs = torch.tensor([full[:-1]])
    labels = torch.tensor(
        [([-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_id])[1:]]
    )
    named = dict(model.named_parameters())
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0},
        ],
        lr=0.001,
    )
    torch.manual_seed(1337)
    results = []
    for _ in range(steps):
        model.eval()
        with torch.no_grad():
            eval_before = F.cross_entropy(
                model(inputs).reshape(-1, tokenizer.vocab_size), labels.flatten()
            ).item()
        optimizer.zero_grad(set_to_none=True)
        before = {name: p.detach().clone() for name, p in named.items()}
        model.train()
        logits = model(inputs)
        logits.retain_grad()
        loss = F.cross_entropy(
            logits.reshape(-1, tokenizer.vocab_size), labels.flatten()
        )
        loss.backward()
        raw = {name: p.grad.clone() for name, p in named.items()}
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        clipped = {name: p.grad.clone() for name, p in named.items()}
        optimizer.step()
        model.eval()
        with torch.no_grad():
            eval_after = F.cross_entropy(
                model(inputs).reshape(-1, tokenizer.vocab_size), labels.flatten()
            ).item()
        results.append(
            {
                "before": before,
                "raw": raw,
                "clipped": clipped,
                "after": {name: p.detach().clone() for name, p in named.items()},
                "states": {
                    name: {k: v.clone() for k, v in optimizer.state[p].items()}
                    for name, p in named.items()
                },
                "loss": loss.item(),
                "evalBefore": eval_before,
                "evalAfter": eval_after,
                "norm": norm.item(),
                "logitGradient": logits.grad.clone(),
                "probabilities": logits.detach().softmax(-1),
                "labels": labels,
            }
        )
    return results


@pytest.mark.parametrize("steps", [1, 2])
def test_real_training_matches_independent_reference_and_fresh_adamw(
    checkpoint: dict[str, Any], steps: int
) -> None:
    trace = _trace(checkpoint, steps=steps)
    reference = _reference(checkpoint, steps)
    detail = trace["step"]
    parameter = detail["selectedParameter"]
    name, row = parameter["name"], parameter["row"]
    expected = reference[-1]
    for key, source in (
        ("before", "before"),
        ("gradRaw", "raw"),
        ("gradClipped", "clipped"),
        ("after", "after"),
    ):
        assert torch.equal(torch.tensor(parameter[key]), expected[source][name][row])
    for index, history in enumerate(trace["history"]):
        assert history["trainLoss"] == reference[index]["loss"]
        assert history["evalLossBefore"] == reference[index]["evalBefore"]
        assert history["evalLossAfter"] == reference[index]["evalAfter"]
        assert history["gradNormBefore"] == reference[index]["norm"]
    assert detail["optimizer"]["step"] == steps
    assert trace["model"]["baseStep"] == 23
    assert trace["experiment"]["freshOptimizer"] is True
    for key, state_key in (("moment1After", "exp_avg"), ("moment2After", "exp_avg_sq")):
        assert torch.equal(
            torch.tensor(parameter[key]), expected["states"][name][state_key][row]
        )
    if steps == 1:
        assert parameter["moment1Before"] == [0] * 8
        assert parameter["moment2Before"] == [0] * 8
    else:
        assert (
            parameter["moment1Before"]
            == reference[0]["states"][name]["exp_avg"][row].tolist()
        )
        assert (
            parameter["moment2Before"]
            == reference[0]["states"][name]["exp_avg_sq"][row].tolist()
        )


def test_shifted_labels_actual_eos_and_ignored_prompt_context_gradient(
    checkpoint: dict[str, Any],
) -> None:
    trace = _trace(checkpoint)
    example = trace["example"]
    tokenizer = checkpoint["tokenizer"]
    full_ids = tokenizer.encode("問：你好。\n答：你好。") + [tokenizer.eos_id]
    assert example["inputIds"] == full_ids[:-1]
    assert example["labels"] == [-100] * 7 + full_ids[8:]
    assert example["selectedTokenIndex"] == 7
    assert example["supervisedTokens"] == 4
    assert example["positions"][-1]["targetToken"] == "<eos>"
    assert example["positions"][-1]["targetId"] == tokenizer.eos_id
    assert all(
        position["targetId"] == full_ids[index + 1]
        for index, position in enumerate(example["positions"])
    )
    for position in example["positions"][:7]:
        assert position["supervised"] is False
        assert position["nll"] is None
        assert position["lossContribution"] == 0
        assert position["logitGradNorm"] == 0
    assert any(p["embeddingGradNorm"] > 0 for p in example["positions"][:7])
    assert sum(p["lossContribution"] for p in example["positions"]) == pytest.approx(
        trace["step"]["loss"]["train"], abs=1e-6
    )
    assert trace["step"]["loss"]["sumNll"] / 4 == pytest.approx(
        trace["step"]["loss"]["train"], abs=1e-6
    )


def test_full_vocabulary_ce_derivative_is_actual_autograd_and_mask_zero(
    checkpoint: dict[str, Any],
) -> None:
    reference = _reference(checkpoint)[0]
    for selected in (0, 7, 10):
        result = _trace(checkpoint, tokenIndex=selected)
        detail = result["step"]["loss"]
        actual = torch.tensor(detail["selectedLogitGradient"])
        assert torch.equal(actual, reference["logitGradient"][0, selected])
        torch.testing.assert_close(
            actual, torch.tensor(detail["expectedLogitGradient"]), atol=1e-7, rtol=1e-6
        )
        assert (
            detail["selectedProbabilities"]
            == reference["probabilities"][0, selected].tolist()
        )
        assert sum(detail["selectedProbabilities"]) == pytest.approx(1.0, abs=1e-6)
        if selected == 0:
            assert actual.eq(0).all()
        else:
            target = detail["selectedTargetId"]
            assert actual[target] < 0
            assert actual.sum().item() == pytest.approx(0.0, abs=1e-7)


def test_gradients_are_real_nodes_with_residual_branch_sums_and_shapes(
    checkpoint: dict[str, Any],
) -> None:
    trace = _trace(checkpoint)
    nodes = trace["step"]["gradients"]
    assert [node["id"] for node in nodes][:4] == [
        "embedding.token",
        "embedding.position",
        "embedding.combined",
        "embedding.dropout",
    ]
    assert nodes[-1]["id"] == "logits"
    assert nodes[-2]["id"] == "final-norm"
    assert len(nodes) == 4 + 6 * 2 + 2
    for node in nodes:
        assert len(node["activation"]) == len(node["gradient"]) == node["shape"][-1]
        assert node["selectedNorm"] == pytest.approx(
            torch.tensor(node["gradient"]).norm().item()
        )
        assert node["globalNorm"] >= node["selectedNorm"] - 1e-7
    by_id = {node["id"]: node for node in nodes}
    assert by_id["embedding.position"]["shape"] == [11, 8]
    assert by_id["embedding.combined"]["shape"] == [1, 11, 8]
    assert (
        by_id["embedding.position"]["gradient"] == by_id["embedding.token"]["gradient"]
    )
    assert (
        by_id["embedding.token"]["gradient"] == by_id["embedding.combined"]["gradient"]
    )
    assert by_id["block.0.output"]["gradient"] == by_id["block.1.input"]["gradient"]
    assert (
        by_id["block.1.output"]["gradient"]
        != by_id["block.1.attention-norm"]["gradient"]
    )
    assert trace["step"]["loss"]["train"] != trace["step"]["loss"]["evalBefore"]


def test_step_prefix_selectors_and_observation_do_not_change_training_trajectory(
    checkpoint: dict[str, Any],
) -> None:
    first = _trace(checkpoint)
    second = _trace(checkpoint, steps=2)
    inspect_first = _trace(checkpoint, steps=2, inspectStep=1)
    change_observer = _trace(
        checkpoint,
        steps=2,
        tokenIndex=0,
        parameterName="final_norm.weight",
        parameterRow=None,
    )
    assert second["history"][0] == first["history"][0]
    assert inspect_first["history"] == second["history"] == change_observer["history"]
    assert first["step"] == inspect_first["step"]
    assert (
        second["history"][1]["evalLossBefore"] == second["history"][0]["evalLossAfter"]
    )
    assert second["step"]["verification"]["historyContinuityMaxError"] == 0


def test_real_clipping_moments_bias_correction_and_adamw_reconstruction(
    checkpoint: dict[str, Any],
) -> None:
    trace = _trace(checkpoint, steps=2, clipNorm=0.1)
    detail = trace["step"]
    parameter = detail["selectedParameter"]
    raw = torch.tensor(parameter["gradRaw"])
    clipped = torch.tensor(parameter["gradClipped"])
    factor = detail["optimizer"]["clipFactor"]
    assert 0 < factor < 1
    torch.testing.assert_close(clipped, raw * factor, atol=0, rtol=0)
    assert detail["optimizer"]["globalNormAfter"] <= 0.1 + 1e-6
    beta1, beta2 = detail["optimizer"]["beta1"], detail["optimizer"]["beta2"]
    m = beta1 * torch.tensor(parameter["moment1Before"]) + (1 - beta1) * clipped
    v = (
        beta2 * torch.tensor(parameter["moment2Before"])
        + (1 - beta2) * clipped.square()
    )
    torch.testing.assert_close(m, torch.tensor(parameter["moment1After"]))
    torch.testing.assert_close(v, torch.tensor(parameter["moment2After"]))
    torch.testing.assert_close(
        m / (1 - beta1**2), torch.tensor(parameter["biasCorrectedMoment1"])
    )
    torch.testing.assert_close(
        v / (1 - beta2**2), torch.tensor(parameter["biasCorrectedMoment2"])
    )
    before = torch.tensor(parameter["before"])
    torch.testing.assert_close(
        torch.tensor(parameter["decayDelta"]), -0.001 * 0.01 * before
    )
    reconstructed = (
        before
        + torch.tensor(parameter["decayDelta"])
        + torch.tensor(parameter["adaptiveDelta"])
    )
    torch.testing.assert_close(
        reconstructed, torch.tensor(parameter["after"]), atol=1e-7, rtol=1e-5
    )
    assert detail["verification"]["clipMaxError"] == 0
    assert detail["verification"]["adamwMaxError"] < 1e-6
    assert detail["verification"]["parameterDeltaMaxError"] == 0


def test_all_unique_parameters_and_vector_no_decay_and_tied_lm_head(
    checkpoint: dict[str, Any],
) -> None:
    trace = _trace(checkpoint, parameterName="final_norm.weight")
    parameters = trace["step"]["parameters"]
    assert sum(p["elements"] for p in parameters) == trace["model"]["parameters"]
    assert len({p["name"] for p in parameters}) == len(parameters)
    assert "token_embedding.weight" in [p["name"] for p in parameters]
    assert "lm_head.weight" not in [p["name"] for p in parameters]
    for parameter in parameters:
        assert parameter["weightDecay"] == (0 if len(parameter["shape"]) == 1 else 0.01)
        assert parameter["changedElements"] <= parameter["elements"]
        assert parameter["maxAbsDelta"] > 0
    selected = trace["step"]["selectedParameter"]
    assert selected["row"] is None
    assert selected["shape"] == [8]
    assert selected["weightDecay"] == 0
    assert selected["decayDelta"] == [0] * 8


def test_source_checkpoint_and_saved_optimizer_stay_bytewise_immutable(
    checkpoint: dict[str, Any],
) -> None:
    original = checkpoint["path"].read_bytes()
    result = _trace(checkpoint, steps=3)
    assert checkpoint["path"].read_bytes() == original
    assert result["model"]["checkpointSha256"] == hashlib.sha256(original).hexdigest()
    assert result["step"]["verification"]["sourceUnchanged"] is True


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"question": "🦄"}, "UNK"),
        ({"answer": "🦄"}, "UNK"),
        ({"answer": "你" * 16}, "exceeds context_length"),
        ({"tokenIndex": 11}, "Token 位置"),
        ({"parameterName": "not_a_parameter"}, "named_parameters"),
        ({"parameterRow": 999}, "真实矩阵"),
        ({"parameterName": "final_norm.weight", "parameterRow": 0}, "一维参数"),
    ],
)
def test_real_model_validation_rejects_unknown_overflow_and_invalid_selectors(
    checkpoint: dict[str, Any], changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _trace(checkpoint, **changes)


def test_source_enum_is_strict(checkpoint: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Unknown training trace source"):
        trace_training_checkpoint(
            checkpoint["path"], DEFAULT_TRAINING_REQUEST, label="test", source="fake"
        )


@pytest.mark.parametrize(
    "patch",
    [
        {"modelId": "../../secret.pt"},
        {"checkpoint": "/tmp/secret"},
        {"question": ""},
        {"answer": " "},
        {"question": "你" * 65},
        {"question": "你好\n答："},
        {"answer": "你好\n問："},
        {"steps": True},
        {"steps": 0},
        {"steps": 13},
        {"steps": 1.5},
        {"inspectStep": 2},
        {"inspectStep": False},
        {"inspectStep": 0},
        {"learningRate": 0},
        {"learningRate": 0.02},
        {"learningRate": float("nan")},
        {"weightDecay": -0.1},
        {"weightDecay": 0.2},
        {"weightDecay": True},
        {"clipNorm": 0},
        {"clipNorm": float("inf")},
        {"seed": -1},
        {"seed": 2**31},
        {"seed": True},
        {"parameterName": "../../file"},
        {"parameterName": ["token_embedding.weight"]},
        {"parameterRow": -1},
        {"parameterRow": True},
        {"tokenIndex": -1},
        {"tokenIndex": 64},
        {"tokenIndex": True},
    ],
)
def test_invalid_public_requests_never_launch_subprocess(
    tmp_path: Path, monkeypatch: Any, patch: dict[str, Any]
) -> None:
    def must_not_launch(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Invalid training input launched a worker")

    monkeypatch.setattr(service.subprocess, "run", must_not_launch)
    with pytest.raises(LifecycleError) as error:
        training_trace_from_registry(tmp_path, {**DEFAULT_TRAINING_REQUEST, **patch})
    assert error.value.status == 400


def _registered_path(root: Path) -> Path:
    path = root / TRACE_REGISTRY["pretrain"][0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not deserialized by service")
    return path


def test_service_fixed_worker_stdin_request_cpu_environment_no_shell(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _registered_path(tmp_path)

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        assert command[1:] == [
            "-m",
            "tinyllm.training_trace_worker",
            "--project-root",
            str(tmp_path),
        ]
        assert json.loads(kwargs["input"]) == DEFAULT_TRAINING_REQUEST
        assert kwargs["timeout"] == 45
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        assert kwargs["env"]["PYTHONPATH"] == str(tmp_path / "src")
        assert "shell" not in kwargs
        return SimpleNamespace(returncode=0, stdout='{"schemaVersion":2}')

    monkeypatch.setattr(service.subprocess, "run", run)
    assert training_trace_from_registry(tmp_path, DEFAULT_TRAINING_REQUEST) == {
        "schemaVersion": 2
    }


def test_service_errors_missing_timeout_invalid_payload_and_concurrency_release(
    tmp_path: Path, monkeypatch: Any
) -> None:
    with pytest.raises(LifecycleError) as missing:
        training_trace_from_registry(tmp_path, DEFAULT_TRAINING_REQUEST)
    assert missing.value.status == 404
    _registered_path(tmp_path)
    failures = [
        (subprocess.TimeoutExpired("training", 45), 504),
        (OSError("missing process"), 503),
        (SimpleNamespace(returncode=1, stdout='{"error":"context exceeded"}'), 422),
        (SimpleNamespace(returncode=1, stdout="[]"), 422),
        (SimpleNamespace(returncode=0, stdout='{"schemaVersion":1}'), 502),
        (SimpleNamespace(returncode=0, stdout="bad-json"), 502),
    ]
    for failure, status in failures:

        def run(*args: Any, failure: Any = failure, **kwargs: Any) -> Any:
            if isinstance(failure, Exception):
                raise failure
            return failure

        monkeypatch.setattr(service.subprocess, "run", run)
        with pytest.raises(LifecycleError) as error:
            training_trace_from_registry(tmp_path, DEFAULT_TRAINING_REQUEST)
        assert error.value.status == status
    assert service._TRAINING_TRACE_SLOT.acquire(blocking=False)
    try:
        with pytest.raises(LifecycleError) as busy:
            training_trace_from_registry(tmp_path, DEFAULT_TRAINING_REQUEST)
        assert busy.value.status == 409
    finally:
        service._TRAINING_TRACE_SLOT.release()


def test_request_shape_and_nullability() -> None:
    assert (
        validate_training_request(DEFAULT_TRAINING_REQUEST) == DEFAULT_TRAINING_REQUEST
    )
    for invalid in ([], None, {"modelId": "pretrain"}):
        with pytest.raises(LifecycleError):
            validate_training_request(invalid)


def test_http_training_trace_retains_loopback_authorization_and_status_codes(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(dashboard, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/sample.txt").write_text("你好。" * 30, encoding="utf-8")
    requests = []

    def trace(root: Path, request: Any) -> dict[str, Any]:
        assert root == tmp_path
        requests.append(request)
        if not request:
            raise LifecycleError(400, "Invalid training trace request")
        return {"schemaVersion": 2, "source": "live-training"}

    monkeypatch.setattr(dashboard, "training_trace_from_registry", trace)
    manager = dashboard.DashboardManager(tmp_path / "api-runs")
    server = dashboard.create_server("127.0.0.1", 0, manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}/api/training-trace"

    def request(value: Any, origin: str | None = None) -> Request:
        headers = {"Content-Type": "application/json"}
        if origin is not None:
            headers["Origin"] = origin
        return Request(base, data=json.dumps(value).encode(), headers=headers)

    try:
        with urlopen(request(DEFAULT_TRAINING_REQUEST), timeout=5) as response:
            assert json.load(response)["source"] == "live-training"
        with pytest.raises(HTTPError) as failure:
            urlopen(request({}), timeout=5)
        assert failure.value.code == 400
        with pytest.raises(HTTPError) as forbidden:
            urlopen(
                request(DEFAULT_TRAINING_REQUEST, "https://evil.example"), timeout=5
            )
        assert forbidden.value.code == 403
        assert requests == [DEFAULT_TRAINING_REQUEST, {}]
    finally:
        server.shutdown()
        manager.close()
        server.server_close()
        thread.join(timeout=3)


def test_optimizer_hyperparameters_and_seed_are_real_and_reproducible(
    checkpoint: dict[str, Any],
) -> None:
    first = _trace(
        checkpoint, clipNorm=10.0, weightDecay=0.0, learningRate=0.002, seed=42
    )
    repeated = _trace(
        checkpoint, clipNorm=10.0, weightDecay=0.0, learningRate=0.002, seed=42
    )
    assert first["history"] == repeated["history"]
    assert first["step"] == repeated["step"]
    assert first["step"]["optimizer"]["clipFactor"] == 1.0
    parameter = first["step"]["selectedParameter"]
    assert parameter["weightDecay"] == 0
    assert parameter["gradRaw"] == parameter["gradClipped"]
    assert parameter["decayDelta"] == [0] * 8
    assert first["step"]["optimizer"]["learningRate"] == 0.002
    assert (
        first["history"][0]["trainLoss"]
        != _trace(checkpoint)["history"][0]["trainLoss"]
    )


def test_worker_cli_serializes_real_result(
    checkpoint: dict[str, Any], monkeypatch: Any, capsys: Any
) -> None:
    import io

    import tinyllm.training_trace_worker as worker

    monkeypatch.setattr(
        worker, "TRACE_REGISTRY", {"pretrain": ("training.pt", "测试权重")}
    )
    monkeypatch.setattr(
        worker.sys,
        "argv",
        ["training_trace_worker", "--project-root", str(checkpoint["path"].parent)],
    )
    monkeypatch.setattr(
        worker.sys, "stdin", io.StringIO(json.dumps(DEFAULT_TRAINING_REQUEST))
    )
    worker.main()
    result = json.loads(capsys.readouterr().out)
    assert result["schemaVersion"] == 2
    assert result["source"] == "live-training"
    assert result["model"]["checkpoint"] == "training.pt"
    assert result["step"]["verification"]["sourceUnchanged"] is True


def test_worker_cli_reports_invalid_request_as_structured_error(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    import io

    import tinyllm.training_trace_worker as worker

    monkeypatch.setattr(
        worker.sys, "argv", ["training_trace_worker", "--project-root", str(tmp_path)]
    )
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO("{}"))
    with pytest.raises(SystemExit) as failure:
        worker.main()
    assert failure.value.code == 1
    assert "请求字段" in json.loads(capsys.readouterr().out)["error"]


def _outcome_inputs(tokenizer: CharTokenizer) -> tuple[str, torch.Tensor, torch.Tensor]:
    prompt = "問：你好。\n答："
    ids = tokenizer.encode(prompt + "你好。") + [tokenizer.eos_id]
    inputs = torch.tensor([ids[:-1]], dtype=torch.long)
    labels = torch.tensor(
        [
            [-100] * (len(tokenizer.encode(prompt)) - 1)
            + tokenizer.encode("你好。")
            + [tokenizer.eos_id]
        ]
    )
    return prompt, inputs, labels


def test_outcomes_all_steps_match_independent_free_generation_and_teacher_forcing(
    checkpoint: dict[str, Any],
) -> None:
    result = _trace(checkpoint, steps=2)
    snapshots = result["outcomes"]["snapshots"]
    assert result["schemaVersion"] == 2
    assert [snapshot["step"] for snapshot in snapshots] == [0, 1, 2]
    assert result["outcomes"]["settings"] == {
        "decoding": "greedy",
        "maxNewTokens": 24,
        "temperature": 1,
        "topK": None,
        "topP": None,
        "dropout": False,
        "contextPolicy": "sliding-window",
        "useKvCache": False,
    }
    reference = _reference(checkpoint, steps=2)
    model, tokenizer, _ = _load_model(
        load_checkpoint(checkpoint["path"]), torch.device("cpu")
    )
    prompt, inputs, labels = _outcome_inputs(tokenizer)
    vocabulary = tokenizer.to_dict()["tokens"]
    model.eval()
    for step, snapshot in enumerate(snapshots):
        if step > 0:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(reference[step - 1]["after"][name])
        with torch.random.fork_rng(devices=[]):
            generated = generate_tokens(
                model,
                tokenizer,
                prompt,
                context_length=16,
                max_new_tokens=24,
                device=torch.device("cpu"),
                greedy=True,
                temperature=1,
                top_k=None,
                top_p=None,
                add_bos=False,
                use_kv_cache=False,
            )
        generation = snapshot["generation"]
        assert generation["tokenIds"] == generated.new_token_ids
        assert generation["text"] == tokenizer.decode(
            generated.new_token_ids, skip_special_tokens=False
        )
        assert len(generation["tokens"]) == len(generated.new_token_ids)
        assert generation["stopReason"] == (
            "eos" if generated.new_token_ids[-1] == tokenizer.eos_id else "max-tokens"
        )
        prefix = tokenizer.encode(prompt)
        with torch.no_grad():
            for index, token in enumerate(generation["tokens"]):
                logits = model(torch.tensor([prefix[-16:]]))[0, -1]
                probabilities = logits.softmax(-1)
                log_probabilities = logits.log_softmax(-1)
                assert token["index"] == index
                assert token["id"] == int(logits.argmax().item())
                assert token["token"] == vocabulary[token["id"]]
                assert token["probability"] == float(probabilities[token["id"]].item())
                assert token["logProbability"] == float(
                    log_probabilities[token["id"]].item()
                )
                assert token["contextLength"] == min(len(prefix), 16)
                assert token["droppedContextTokens"] == max(0, len(prefix) - 16)
                assert [t["id"] for t in token["topTokens"]] == torch.topk(
                    logits, 5
                ).indices.tolist()
                for top in token["topTokens"]:
                    assert top["token"] == vocabulary[top["id"]]
                    assert top["probability"] == float(probabilities[top["id"]].item())
                prefix.append(token["id"])
            full_logits = model(inputs)
            expected_loss = F.cross_entropy(
                full_logits.reshape(-1, tokenizer.vocab_size), labels.flatten()
            )
            assert snapshot["evalLoss"] == float(expected_loss.item())
            probabilities = full_logits.softmax(-1)
            log_probabilities = full_logits.log_softmax(-1)
            assert len(snapshot["reference"]) == 4
            for index, token in enumerate(snapshot["reference"]):
                position = len(tokenizer.encode(prompt)) - 1 + index
                target = int(labels[0, position].item())
                assert token["index"] == index
                assert token["position"] == position
                assert token["targetId"] == target
                assert token["targetToken"] == vocabulary[target]
                assert token["probability"] == float(
                    probabilities[0, position, target].item()
                )
                assert token["nll"] == -float(
                    log_probabilities[0, position, target].item()
                )
                assert [t["id"] for t in token["topTokens"]] == torch.topk(
                    full_logits[0, position], 5
                ).indices.tolist()
            assert sum(
                token["nll"] for token in snapshot["reference"]
            ) / 4 == pytest.approx(snapshot["evalLoss"], abs=1e-6)
    assert snapshots[0]["evalLoss"] == result["history"][0]["evalLossBefore"]
    for index, history in enumerate(result["history"], start=1):
        assert snapshots[index]["evalLoss"] == history["evalLossAfter"]


def test_outcomes_preserve_rng_training_mode_and_all_parameters(
    checkpoint: dict[str, Any],
) -> None:
    model, tokenizer, _ = _load_model(
        load_checkpoint(checkpoint["path"]), torch.device("cpu")
    )
    prompt, inputs, labels = _outcome_inputs(tokenizer)
    model.train()
    state = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    torch.manual_seed(42)
    rng_before = torch.random.get_rng_state().clone()
    first = _capture_outcome(model, tokenizer, prompt, inputs, labels, 0)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert model.training is True
    repeated = _capture_outcome(model, tokenizer, prompt, inputs, labels, 0)
    assert first == repeated
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert all(
        torch.equal(parameter, state[name])
        for name, parameter in model.named_parameters()
    )
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("special_name", ["eos", "bos", "unk"])
def test_generation_keeps_special_tokens_eos_stop_and_real_sliding_window(
    checkpoint: dict[str, Any],
    special_name: str,
) -> None:
    model, tokenizer, _ = _load_model(
        load_checkpoint(checkpoint["path"]), torch.device("cpu")
    )
    prompt, inputs, labels = _outcome_inputs(tokenizer)
    target = tokenizer.special_token_ids[special_name]
    # A real TinyGPT with constant final hidden vector and a decisive LM row.
    # This lets the EOS and overflow paths be tested without mocking generation.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.final_norm.bias.fill_(1)
        model.lm_head.weight[target].fill_(1)
    observed = _capture_outcome(model, tokenizer, prompt, inputs, labels, 0)
    generated = observed["generation"]
    length = 1 if special_name == "eos" else 24
    assert generated["tokenIds"] == [target] * length
    assert generated["text"] == tokenizer.special_tokens[special_name] * length
    assert generated["stopReason"] == ("eos" if special_name == "eos" else "max-tokens")
    for index, token in enumerate(generated["tokens"]):
        assert token["contextLength"] == min(8 + index, 16)
        assert token["droppedContextTokens"] == max(0, 8 + index - 16)
        assert token["id"] == target
        assert token["probability"] > 0.99
        assert len(token["topTokens"]) == 5
        assert sum(t["probability"] for t in token["topTokens"]) < 1
    assert observed["reference"][-1]["targetId"] == tokenizer.eos_id
    if special_name != "eos":
        assert generated["tokens"][-1]["droppedContextTokens"] > 0
        with torch.random.fork_rng(devices=[]):
            existing = generate_tokens(
                model,
                tokenizer,
                prompt,
                context_length=16,
                max_new_tokens=24,
                device=torch.device("cpu"),
                greedy=True,
                use_kv_cache=False,
            )
        assert existing.new_token_ids == generated["tokenIds"]


def test_outcome_capture_selectors_and_more_steps_keep_identical_prefix(
    checkpoint: dict[str, Any],
) -> None:
    one = _trace(checkpoint)
    two = _trace(checkpoint, steps=2)
    changed = _trace(
        checkpoint,
        steps=2,
        inspectStep=1,
        tokenIndex=0,
        parameterName="final_norm.bias",
    )
    assert one["outcomes"]["snapshots"] == two["outcomes"]["snapshots"][:2]
    assert changed["outcomes"] == two["outcomes"]
    assert changed["history"] == two["history"]
    assert changed["step"]["verification"]["sourceUnchanged"] is True


def test_position_nll_accounting_matches_training_kernel_for_confident_wide_vocab(
    checkpoint: dict[str, Any],
) -> None:
    tokenizer = CharTokenizer()
    tokenizer.train("問：\n答：你好。" + "".join(chr(0x4E00 + i) for i in range(4380)))
    config = ExperimentConfig.from_dict(
        {
            **checkpoint["config"].to_dict(),
            "model": {
                **checkpoint["config"].to_dict()["model"],
                "vocab_size": tokenizer.vocab_size,
            },
        }
    )
    model = build_model(config.model)
    # A tiny real model with a wide vocabulary and sharply peaked distribution.
    # The [N,C,T] CE kernel loses small exp-tail contributions at float32 here;
    # the displayed per-position NLL must use the actual training reduction.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.final_norm.bias.fill_(1)
        model.lm_head.weight[tokenizer.encode("你")[0]].fill_(2.5)
    save_checkpoint(
        checkpoint["path"],
        model=model,
        optimizer=torch.optim.AdamW(model.parameters()),
        step=23,
        tokens_seen=1200,
        config=config.to_dict(),
        tokenizer=tokenizer,
        tokenizer_path=None,
        data_fingerprint="test-wide-confident-vocabulary",
        resume_signature_value=resume_signature(config.to_dict()),
        resume_environment_value=resume_environment(torch.device("cpu"), torch.float32),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=1.2,
    )
    result = _trace(checkpoint, answer="你")
    prompt = result["example"]["prompt"]
    inputs = torch.tensor([result["example"]["inputIds"]])
    labels = torch.tensor([result["example"]["labels"]])
    model.eval()
    with torch.no_grad():
        logits = model(inputs)
        training_loss = F.cross_entropy(
            logits.reshape(-1, tokenizer.vocab_size), labels.flatten()
        )
        old_nll = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    count = result["example"]["supervisedTokens"]
    assert abs(float(old_nll.sum().item()) / count - float(training_loss.item())) > 1e-6
    position_nll = sum(
        position["nll"] or 0.0 for position in result["example"]["positions"]
    )
    assert position_nll / count == pytest.approx(
        result["step"]["loss"]["train"], rel=0, abs=1e-6
    )
    assert result["step"]["loss"]["sumNll"] / count == pytest.approx(
        result["step"]["loss"]["train"], rel=0, abs=1e-6
    )
    assert result["step"]["loss"]["train"] == float(training_loss.item())
    assert (
        result["outcomes"]["snapshots"][0]["reference"][0]["position"]
        == len(tokenizer.encode(prompt)) - 1
    )
