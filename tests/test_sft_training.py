from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from tinyllm.checkpoint import load_checkpoint, resume_environment, save_checkpoint
from tinyllm.config import ExperimentConfig
from tinyllm.model import build_model
from tinyllm.sft import (
    SFTConfig,
    assistant_training_loss,
    evaluate_sft,
    file_sha256,
    train_sft,
)
from tinyllm.sft_data import collate_examples, encode_conversations
from tinyllm.tokenizer.char import CharTokenizer
from tinyllm.train import build_optimizer, language_model_loss


def _record(sample_id: str, question: str, answer: str) -> dict:
    return {
        "id": sample_id,
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


def _base_and_settings(tmp_path: Path) -> tuple[Path, SFTConfig]:
    tokenizer = CharTokenizer()
    tokenizer.train("問：答：\n你好您好早安。再見謝謝不客氣")
    tokenizer.save(tmp_path / "tokenizer.json")
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    for path, records in (
        (train, [_record("t1", "你好", "你好。"), _record("t2", "謝謝", "不客氣。")]),
        (validation, [_record("v1", "您好", "你好。")]),
    ):
        path.write_text(
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in records
            ),
            encoding="utf-8",
        )
    config = ExperimentConfig.from_dict(
        {
            "seed": 17,
            "data": {"train_files": [str(train)]},
            "tokenizer": {"type": "char", "path": str(tmp_path / "tokenizer.json")},
            "model": {
                "type": "gpt",
                "vocab_size": tokenizer.vocab_size,
                "context_length": 32,
                "n_layers": 1,
                "d_model": 16,
                "n_heads": 2,
                "d_ff": 32,
                "dropout": 0.0,
            },
            "training": {"batch_size": 2, "max_steps": 100, "device": "cpu"},
        }
    )
    torch.manual_seed(17)
    model = build_model(config.model)
    optimizer = build_optimizer(model, config.training)
    examples = encode_conversations([_record("b1", "早安", "你好。")], tokenizer, 32)
    inputs, labels = collate_examples(examples)
    language_model_loss(model(inputs), labels).backward()
    optimizer.step()
    # A base counter/optimizer trajectory must not carry over into SFT.
    for state in optimizer.state.values():
        state["step"].fill_(42)
    base_path = tmp_path / "base.pt"
    save_checkpoint(
        base_path,
        model=model,
        optimizer=optimizer,
        step=42,
        tokens_seen=123456,
        config=config.to_dict(),
        tokenizer=tokenizer,
        tokenizer_path=tmp_path / "tokenizer.json",
        data_fingerprint="base-data",
        resume_signature_value="base-resume",
        resume_environment_value=resume_environment(torch.device("cpu"), torch.float32),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=0.001,
    )
    return base_path, SFTConfig(
        base_checkpoint=str(base_path),
        train_file=str(train),
        validation_file=str(validation),
        output_dir=str(tmp_path / "sft"),
        max_steps=30,
        warmup_steps=0,
        learning_rate=0.01,
        min_learning_rate=0.001,
        batch_size=2,
        eval_interval=10,
        device="cpu",
    )


def test_sft_fresh_optimizer_loss_improvement_and_base_protection(
    tmp_path: Path,
) -> None:
    base_path, settings = _base_and_settings(tmp_path)
    before = file_sha256(base_path)
    best_path = train_sft(settings)
    latest = load_checkpoint(Path(settings.output_dir) / "checkpoints/latest.pt")
    best = load_checkpoint(best_path)
    base = load_checkpoint(base_path)
    assert file_sha256(base_path) == before
    assert latest["step"] == 30
    assert all(
        state["step"].item() == 30
        for state in latest["optimizer_state"]["state"].values()
    )
    assert latest["config"]["model"] == base["config"]["model"]
    assert latest["tokenizer"] == base["tokenizer"]
    assert latest["tokens_seen"] < base["tokens_seen"]
    metadata = latest["extra_state"]["sft"]
    assert metadata["base_step"] == 42
    assert metadata["base_checkpoint_sha256"] == before
    assert metadata["loss_scope"] == "assistant"
    assert metadata["resume_supported"] is False
    assert metadata["supervised_tokens_seen"] < metadata["input_tokens_seen"]
    summary = json.loads((Path(settings.output_dir) / "summary.json").read_text())
    assert summary["final_train"]["loss"] < summary["initial_train"]["loss"] / 2
    assert summary["best_validation_loss"] < summary["initial_validation"]["loss"]
    assert best["step"] == summary["best_step"]
    with pytest.raises(ValueError, match="new or empty"):
        train_sft(settings)


def test_sft_initializes_exact_base_weights_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_path, settings = _base_and_settings(tmp_path)
    base = load_checkpoint(base_path)
    inspected = []

    def inspect_initialization(model, training):
        for name, weights in base["model_state"].items():
            torch.testing.assert_close(
                model.state_dict()[name], weights, rtol=0, atol=0
            )
        optimizer = build_optimizer(model, training)
        assert not optimizer.state
        inspected.append(True)
        return optimizer

    monkeypatch.setattr("tinyllm.sft.build_optimizer", inspect_initialization)
    train_sft(replace(settings, max_steps=1, eval_interval=1))
    assert inspected == [True]


def test_sft_validation_weights_only_assistant_tokens() -> None:
    tokenizer = CharTokenizer()
    tokenizer.train("問：答：\n甲乙丙丁")
    examples = encode_conversations(
        [_record("a", "甲", "乙"), _record("b", "丙", "丁丁丁")], tokenizer, 32
    )
    config = ExperimentConfig.from_dict(
        {
            "data": {"train_files": ["unused"]},
            "model": {
                "type": "gpt",
                "vocab_size": tokenizer.vocab_size,
                "context_length": 32,
                "n_layers": 1,
                "d_model": 16,
                "n_heads": 2,
                "d_ff": 32,
                "dropout": 0.0,
            },
        }
    )
    model = build_model(config.model)
    model.train()
    whole = evaluate_sft(model, examples, batch_size=2, device=torch.device("cpu"))
    separate = evaluate_sft(model, examples, batch_size=1, device=torch.device("cpu"))
    assert whole["supervised_tokens"] == 6
    assert whole["loss"] == pytest.approx(separate["loss"], rel=1e-6)
    assert whole["example_loss"] == pytest.approx(separate["example_loss"], rel=1e-6)
    assert model.training


def test_example_weighting_gives_short_and_long_answers_equal_influence() -> None:
    logits = torch.tensor(
        [[[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]]],
        requires_grad=True,
    )
    labels = torch.tensor([[1, -100, -100], [1, 1, 1]])
    short = torch.logsumexp(logits[0, 0], dim=0) - logits[0, 0, 1]
    long = torch.logsumexp(logits[1, 0], dim=0) - logits[1, 0, 1]
    balanced = assistant_training_loss(logits, labels, "example")
    token_weighted = assistant_training_loss(logits, labels, "token")
    torch.testing.assert_close(balanced, (short + long) / 2)
    torch.testing.assert_close(token_weighted, (short + 3 * long) / 4)
    balanced.backward()
    assert torch.count_nonzero(logits.grad[0, 1:]) == 0
    with pytest.raises(ValueError, match="supervised"):
        assistant_training_loss(logits, torch.full_like(labels, -100), "example")
    with pytest.raises(ValueError, match="weighting"):
        assistant_training_loss(logits, labels, "invalid")


def test_example_weighted_run_records_selection_metric(tmp_path: Path) -> None:
    _, settings = _base_and_settings(tmp_path)
    best_path = train_sft(
        replace(settings, max_steps=2, eval_interval=1, loss_weighting="example")
    )
    checkpoint = load_checkpoint(best_path)
    metadata = checkpoint["extra_state"]["sft"]
    assert metadata["loss_weighting"] == "example"
    assert metadata["selection_metric"] == "assistant_example_mean_validation_loss"
    summary = json.loads((Path(settings.output_dir) / "summary.json").read_text())
    assert (
        summary["best_validation_loss"] <= summary["initial_validation"]["example_loss"]
    )
    assert "example_loss" in summary["final_validation"]


@pytest.mark.parametrize(
    "override",
    [
        {"max_steps": 0},
        {"batch_size": 0},
        {"learning_rate": float("nan")},
        {"min_learning_rate": 1.0},
        {"warmup_steps": 600},
        {"loss_weighting": "unknown"},
    ],
)
def test_sft_invalid_settings(override: dict) -> None:
    fields = asdict(SFTConfig("base", "train", "validation", "output"))
    fields.update(override)
    with pytest.raises(ValueError):
        SFTConfig(**fields).training_config()
