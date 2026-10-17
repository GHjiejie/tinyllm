from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.nn import functional as F

from tinyllm.checkpoint import resume_environment, resume_signature, save_checkpoint
from tinyllm.config import ExperimentConfig
from tinyllm.model import build_model
from tinyllm.sft_data import collate_examples, encode_conversations
from tinyllm.sft_evaluate import (
    build_sft_comparison_report,
    chat_from_checkpoint,
    evaluate_assistant_loss,
    render_markdown,
    write_sft_comparison_report,
)
from tinyllm.tokenizer.char import CharTokenizer


def _conversation(identifier: str, question: str, answer: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )


@pytest.fixture
def short_qa_checkpoints(tmp_path: Path) -> dict[str, Any]:
    tokenizer = CharTokenizer()
    tokenizer.train("問：\n答：你好。天氣如何今天晴謝再見")
    config = ExperimentConfig.from_dict(
        {
            "name": "sft-evaluation-test",
            "data": {"train_files": [str(tmp_path / "unused.txt")]},
            "model": {
                "type": "bigram",
                "vocab_size": tokenizer.vocab_size,
                "context_length": 32,
            },
            "training": {"device": "cpu"},
        }
    )
    model = build_model(config.model)
    with torch.no_grad():
        model.token_embedding.weight.zero_()
        model.token_embedding.weight[:, tokenizer.eos_id] = 9.0
    base_path = tmp_path / "base.pt"
    save_checkpoint(
        base_path,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters()),
        step=3,
        tokens_seen=100,
        config=config.to_dict(),
        tokenizer=tokenizer,
        tokenizer_path=None,
        data_fingerprint="original-pretraining-data",
        resume_signature_value=resume_signature(config.to_dict()),
        resume_environment_value=resume_environment(torch.device("cpu"), torch.float32),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=3.0,
    )
    validation_file = tmp_path / "validation.jsonl"
    records = [
        _conversation("greeting", "你好", "好。"),
        _conversation("farewell", "再見", "再見。"),
    ]
    _write_jsonl(validation_file, records)
    probes_file = tmp_path / "probes.jsonl"
    _write_jsonl(probes_file, [_conversation("weather", "今天天氣如何", "天晴。")])
    tuned_path = tmp_path / "sft.pt"
    tuned = torch.load(base_path, weights_only=False)
    weights = tuned["model_state"]["token_embedding.weight"]
    for previous, following in (("：", "好"), ("好", "。")):
        previous_id = tokenizer.encode(previous)[0]
        weights[previous_id].zero_()
        weights[previous_id, tokenizer.encode(following)[0]] = 9.0
    tuned["extra_state"] = {
        "sft": {
            "template_version": "tinyllm-short-qa-v1",
            "validation_fingerprint": hashlib.sha256(
                validation_file.read_bytes()
            ).hexdigest(),
            "base_checkpoint_sha256": hashlib.sha256(
                base_path.read_bytes()
            ).hexdigest(),
            "train_fingerprint": "short-qa-training-data",
            "best_step": 3,
        }
    }
    torch.save(tuned, tuned_path)
    return {
        "base": base_path,
        "sft": tuned_path,
        "validation": validation_file,
        "probes": probes_file,
        "tokenizer": tokenizer,
        "records": records,
        "model": model,
    }


def test_comparison_lists_every_example_and_preserves_base(
    short_qa_checkpoints: dict[str, Any], tmp_path: Path
) -> None:
    fixture = short_qa_checkpoints
    original_bytes = fixture["base"].read_bytes()
    report = build_sft_comparison_report(
        fixture["base"],
        fixture["sft"],
        fixture["validation"],
        probes_file=fixture["probes"],
        device_name="cpu",
        max_new_tokens=99,
    )
    assert [row["id"] for row in report["validation_results"]] == [
        "greeting",
        "farewell",
    ]
    assert [row["id"] for row in report["probe_results"]] == ["weather"]
    first = report["validation_results"][0]
    assert first["base"]["answer"] == ""
    assert first["base"]["raw_answer"] == "<eos>"
    assert first["sft"]["answer"] == "好。"
    assert first["sft"]["raw_answer"] == "好。<eos>"
    assert first["sft"]["eos_stopped"] is True
    assert first["sft"]["exact_match"] is True
    assert first["sft"]["generated_tokens"] == 3
    assert first["sft"]["new_token_ids"][-1] == fixture["tokenizer"].eos_id
    assert first["sft"]["context_budget_limited"] is True
    assert first["sft"]["max_new_tokens"] + first["sft"]["prompt_tokens"] == 32
    assert first["sft"]["prompt_truncated"] is False
    assert report["sft"]["validation_generation"]["reference_exact_matches"] == 1
    assert report["sft"]["validation_generation"]["prompt_truncation_rate"] == 0
    assert report["base"]["assistant_validation"]["supervised_tokens"] == 7
    assert report["settings"]["input_unknown_tokens"] == 0
    assert report["checkpoint_step"] == report["best_step"] == 3
    assert report["checkpoint_selection"]["validation_used_for_selection"] is True
    assert (
        report["checkpoint_selection"]["probes_used_for_training_or_selection"] is False
    )
    output_path = tmp_path / "comparison.json"
    markdown_path = tmp_path / "comparison.md"
    write_sft_comparison_report(report, output_path, markdown_path)
    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    markdown = render_markdown(report)
    assert "不能作为未见意图泛化的证据" in markdown
    assert "该验证集不是独立测试集" in markdown
    assert "边界探测不参与训练或检查点选择" in markdown
    assert "greeting / 你好" in markdown
    assert "farewell / 再見" in markdown
    assert "weather / 今天天氣如何" in markdown
    assert "好。&lt;eos&gt;" in markdown
    assert fixture["base"].read_bytes() == original_bytes
    with pytest.raises(ValueError, match="output paths"):
        write_sft_comparison_report(report, fixture["base"], markdown_path)
    assert fixture["base"].read_bytes() == original_bytes


def test_assistant_loss_is_weighted_by_nonmasked_tokens(
    short_qa_checkpoints: dict[str, Any],
) -> None:
    fixture = short_qa_checkpoints
    records = [
        _conversation("short", "你好", "好"),
        _conversation("long", "你好", "再見。再見。"),
    ]
    examples = encode_conversations(records, fixture["tokenizer"], 32)
    inputs, labels = collate_examples(examples, device=torch.device("cpu"))
    logits = fixture["model"](inputs)
    expected = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
    ).item()
    model = fixture["model"]
    model.train()
    metrics = evaluate_assistant_loss(
        model, examples, device=torch.device("cpu"), batch_size=1
    )
    assert model.training is True
    assert metrics["loss"] == pytest.approx(expected, abs=1e-6)
    assert metrics["supervised_tokens"] == 9
    assert metrics["examples"] == 2
    assert evaluate_assistant_loss(
        model, examples, device=torch.device("cpu"), batch_size=2
    )["loss"] == pytest.approx(metrics["loss"], abs=1e-6)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("validation_fingerprint", "wrong", "Validation file fingerprint"),
        ("base_checkpoint_sha256", "wrong", "Base checkpoint fingerprint"),
        ("template_version", "unknown-template", "template version"),
    ],
)
def test_comparison_rejects_mismatched_identity(
    short_qa_checkpoints: dict[str, Any], field: str, value: str, message: str
) -> None:
    fixture = short_qa_checkpoints
    payload = torch.load(fixture["sft"], weights_only=False)
    payload["extra_state"]["sft"][field] = value
    torch.save(payload, fixture["sft"])
    with pytest.raises(ValueError, match=message):
        build_sft_comparison_report(
            fixture["base"], fixture["sft"], fixture["validation"], device_name="cpu"
        )


def test_comparison_rejects_model_config_mismatch(
    short_qa_checkpoints: dict[str, Any],
) -> None:
    fixture = short_qa_checkpoints
    payload = torch.load(fixture["sft"], weights_only=False)
    payload["config"]["model"]["context_length"] += 1
    torch.save(payload, fixture["sft"])
    with pytest.raises(ValueError, match="model config must match"):
        build_sft_comparison_report(
            fixture["base"], fixture["sft"], fixture["validation"], device_name="cpu"
        )


def test_chat_checks_template_vocabulary_and_context(
    short_qa_checkpoints: dict[str, Any],
) -> None:
    fixture = short_qa_checkpoints
    answer = chat_from_checkpoint(fixture["sft"], "你好", device_name="cpu")
    assert answer["answer"] == "好。"
    assert answer["eos_stopped"] is True
    limited = chat_from_checkpoint(
        fixture["sft"], "你好", device_name="cpu", max_new_tokens=1
    )
    assert limited["answer"] == "好"
    assert limited["stop_reason"] == "max_new_tokens"
    with pytest.raises(ValueError, match="unknown tokens"):
        chat_from_checkpoint(fixture["sft"], "不存在的字", device_name="cpu")
    with pytest.raises(ValueError, match="context space"):
        chat_from_checkpoint(fixture["sft"], "你" * 32, device_name="cpu")
    with pytest.raises(ValueError, match="template metadata"):
        chat_from_checkpoint(fixture["base"], "你好", device_name="cpu")
    with pytest.raises(ValueError, match="must be positive"):
        chat_from_checkpoint(
            fixture["sft"], "你好", max_new_tokens=0, device_name="cpu"
        )


def test_single_turn_chat_cli(short_qa_checkpoints: dict[str, Any]) -> None:
    fixture = short_qa_checkpoints
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tinyllm.sft_evaluate",
            "chat",
            "--checkpoint",
            str(fixture["sft"]),
            "--prompt",
            "你好",
            "--device",
            "cpu",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["answer"] == "好。"


@pytest.mark.parametrize("special_name", ["unk", "bos"])
def test_generated_special_tokens_remain_visible_and_prevent_exact_match(
    short_qa_checkpoints: dict[str, Any], special_name: str
) -> None:
    fixture = short_qa_checkpoints
    tokenizer = fixture["tokenizer"]
    payload = torch.load(fixture["sft"], weights_only=False)
    weights = payload["model_state"]["token_embedding.weight"]
    good_id = tokenizer.encode("好")[0]
    special_id = tokenizer.special_token_ids[special_name]
    weights[good_id].zero_()
    weights[good_id, special_id] = 9.0
    weights[special_id].zero_()
    weights[special_id, tokenizer.encode("。")[0]] = 9.0
    torch.save(payload, fixture["sft"])
    report = build_sft_comparison_report(
        fixture["base"], fixture["sft"], fixture["validation"], device_name="cpu"
    )
    generated = report["validation_results"][0]["sft"]
    assert generated["answer"] == f"好<{special_name}>。"
    assert generated["raw_answer"] == f"好<{special_name}>。<eos>"
    assert generated["exact_match"] is False
    assert generated["eos_stopped"] is True
    assert generated["generated_unknown_tokens"] == int(special_name == "unk")
    assert (
        chat_from_checkpoint(fixture["sft"], "你好", device_name="cpu")["answer"]
        == generated["answer"]
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_evaluation_rejects_nonfinite_loss_and_restores_mode(
    short_qa_checkpoints: dict[str, Any], value: float
) -> None:
    fixture = short_qa_checkpoints
    model = fixture["model"]
    examples = encode_conversations(fixture["records"], fixture["tokenizer"], 32)
    model.train()
    with torch.no_grad():
        model.token_embedding.weight.fill_(value)
    with pytest.raises(RuntimeError, match="Non-finite assistant evaluation loss"):
        evaluate_assistant_loss(model, examples, device=torch.device("cpu"))
    assert model.training is True
