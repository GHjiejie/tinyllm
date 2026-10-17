from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

import tinyllm.sft_benchmark as benchmark
from tinyllm.checkpoint import resume_environment, resume_signature, save_checkpoint
from tinyllm.config import ExperimentConfig
from tinyllm.model import build_model
from tinyllm.sft_data import TEMPLATE_VERSION
from tinyllm.tokenizer.char import CharTokenizer


def _record(identifier: str, question: str, answer: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


def _jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def _freeze(test: Path, manifest_path: Path) -> dict[str, Any]:
    records = [json.loads(line) for line in test.read_text().splitlines()]
    manifest = {
        "schema_version": 1,
        "purpose": "independent_final_test",
        "template_version": TEMPLATE_VERSION,
        "frozen_at": "2026-01-01T00:00:00+08:00",
        "test_sha256": benchmark.file_sha256(test),
        "test_used_for_training_or_selection": False,
        "scoring": {
            "normalization": benchmark.NORMALIZATION,
            "accepted_answers_frozen": True,
            "substring_matching": False,
        },
        "category_counts": {"short": len(records) - 1, "semantic": 1},
        "samples": [
            {
                "id": record["id"],
                "category": "semantic" if index == len(records) - 1 else "short",
                "question_sha256": hashlib.sha256(
                    record["messages"][0]["content"].encode()
                ).hexdigest(),
                "accepted_answers": [record["messages"][1]["content"]],
                "scoring_rule": (
                    "manual_semantic"
                    if index == len(records) - 1
                    else "exact_normalized"
                ),
                **(
                    {"semantic_criterion": "Read the full answer for relevance."}
                    if index == len(records) - 1
                    else {}
                ),
            }
            for index, record in enumerate(records)
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest


@pytest.fixture
def fixture(tmp_path: Path) -> dict[str, Any]:
    tokenizer = CharTokenizer()
    tokenizer.train("問：\n答：你好。天氣如何今天晴謝再見誰在讀書小明完全不同")
    config = ExperimentConfig.from_dict(
        {
            "name": "benchmark-test",
            "data": {"train_files": [str(tmp_path / "pretraining.txt")]},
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
        model.token_embedding.weight[:, tokenizer.eos_id] = 10.0
    base = tmp_path / "base.pt"
    save_checkpoint(
        base,
        model=model,
        optimizer=torch.optim.AdamW(model.parameters()),
        step=3,
        tokens_seen=100,
        config=config.to_dict(),
        tokenizer=tokenizer,
        tokenizer_path=None,
        data_fingerprint="pretraining",
        resume_signature_value=resume_signature(config.to_dict()),
        resume_environment_value=resume_environment(torch.device("cpu"), torch.float32),
        train_batcher_rng_state=torch.Generator().get_state(),
        best_validation_loss=3.0,
    )
    exclusions = []
    for index, question in enumerate(("謝謝", "今天晴", "天晴", "不同")):
        source = tmp_path / f"exclude-{index}.jsonl"
        _jsonl(source, [_record(f"exclude-{index}", question, "好。")])
        exclusions.append(source)
    previous = tmp_path / "previous.pt"
    optimized = tmp_path / "optimized.pt"
    for path, ancestor, answer, splits, metric in (
        (previous, base, "好。", exclusions[:2], None),
        (
            optimized,
            previous,
            "再見。",
            exclusions[2:],
            "assistant_example_mean_validation_loss",
        ),
    ):
        payload = torch.load(base, weights_only=False)
        weights = payload["model_state"]["token_embedding.weight"]
        for before, after in zip("：" + answer, answer, strict=False):
            source_id, target_id = (
                tokenizer.encode(before)[0],
                tokenizer.encode(after)[0],
            )
            weights[source_id].zero_()
            weights[source_id, target_id] = 10.0
        payload["extra_state"] = {
            "sft": {
                "template_version": TEMPLATE_VERSION,
                "train_fingerprint": benchmark.file_sha256(splits[0]),
                "validation_fingerprint": benchmark.file_sha256(splits[1]),
                "base_checkpoint": str(ancestor),
                "base_checkpoint_sha256": benchmark.file_sha256(ancestor),
                "best_step": 3,
                **({"selection_metric": metric} if metric else {}),
            }
        }
        torch.save(payload, path)
    test = tmp_path / "test.jsonl"
    _jsonl(
        test,
        [
            _record("literal", "你好", "好。"),
            _record("normalized", "天氣如何", "好"),
            _record("semantic", "誰在讀書", "小明。"),
        ],
    )
    manifest_path = tmp_path / "test-manifest.json"
    _freeze(test, manifest_path)
    return {
        "models": {"previous": previous, "optimized": optimized, "base": base},
        "test": test,
        "manifest": manifest_path,
        "exclusions": exclusions,
        "tokenizer": tokenizer,
    }


def _report(fixture: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    arguments = {"exclusion_files": fixture["exclusions"], "device_name": "cpu"}
    arguments.update(kwargs)
    return benchmark.build_benchmark_report(
        fixture["models"], fixture["test"], fixture["manifest"], **arguments
    )


def test_frozen_rubric_annotations_preserve_the_matching_contract(fixture) -> None:
    path = fixture["manifest"]
    manifest = json.loads(path.read_text())
    manifest["scoring"].update(
        {
            "normalization_algorithm": benchmark.NORMALIZATION_ALGORITHM,
            "strict_instruction_rule": "Exact output, preserving whitespace.",
            "manual_semantic_rule": "Other responses need separate human review.",
            "nontermination_rule": "Report EOS separately.",
        }
    )
    path.write_text(json.dumps(manifest, ensure_ascii=False))
    report = _report(fixture, expected_manifest_sha256=benchmark.file_sha256(path))
    assert report["summary"]["previous"]["reference_normalized_matches"] == 2
    manifest["scoring"]["normalization_algorithm"] = "Remove all punctuation"
    path.write_text(json.dumps(manifest, ensure_ascii=False))
    with pytest.raises(ValueError, match="scoring metadata"):
        _report(fixture)


def test_real_generation_once_per_model_lists_all_answers_and_provenance(
    fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original_load = benchmark._load_model
    calls = []

    def load(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[0])
        return original_load(*args, **kwargs)

    monkeypatch.setattr(benchmark, "_load_model", load)
    report = _report(fixture, max_new_tokens=99)
    assert len(calls) == 3
    assert len(report["results"]) == 3
    literal, normalized, semantic = report["results"]
    assert literal["models"]["previous"]["answer"] == "好。"
    assert literal["models"]["previous"]["raw_answer"] == "好。<eos>"
    assert literal["models"]["optimized"]["answer"] == "再見。"
    assert literal["models"]["base"]["raw_answer"] == "<eos>"
    assert (
        literal["models"]["previous"]["new_token_ids"][-1]
        == fixture["tokenizer"].eos_id
    )
    assert normalized["models"]["previous"]["exact_match"] is False
    assert normalized["models"]["previous"]["normalized_match"] is True
    assert semantic["scoring_rule"] == "manual_semantic"
    summary = report["summary"]["previous"]
    assert summary["reference_exact_matches"] == 1
    assert summary["reference_normalized_matches"] == 2
    assert summary["eos_stops"] == 3
    assert summary["manual_semantic_examples"] == 1
    assert report["categories"]["short"]["previous"]["examples"] == 2
    result = literal["models"]["previous"]
    assert result["prompt_tokens"] + result["max_new_tokens"] == 32
    assert result["context_budget_limited"] is True
    assert result["prompt_truncated"] is False
    assert report["settings"]["input_unknown_tokens"] == 0
    ancestry = report["models"]["optimized"]["ancestry"]
    assert [stage["stage"] for stage in ancestry] == ["sft", "sft", "pretraining"]
    assert ancestry[0]["selection_metric"] == "assistant_example_mean_validation_loss"
    assert ancestry[1]["selection_metric"] == "assistant_token_weighted_validation_loss"
    assert all(model["sha256"] for model in report["models"].values())
    output, markdown = tmp_path / "result.json", tmp_path / "result.md"
    benchmark.write_benchmark_report(report, output, markdown)
    assert json.loads(output.read_text()) == report
    assert "好。&lt;eos&gt;" in markdown.read_text()
    assert all(row["id"] in markdown.read_text() for row in report["results"])
    assert "不代表通用对话准确率" in markdown.read_text()


@pytest.mark.parametrize(
    ("answer", "accepted", "exact", "normalized"),
    [
        ("三", ["三"], True, True),
        (" ３。 ", ["3"], False, True),
        ("三。", ["三"], False, True),
        ("三。。", ["三"], False, True),
        ("三個", ["三"], False, False),
        ("答案是三", ["三"], False, False),
        ("三<unk>。", ["三"], False, False),
        ("其他", ["別的", "其他"], True, True),
        ("好！", ["好"], False, False),
    ],
)
def test_matching_is_whole_string_and_only_frozen_normalization(
    answer: str, accepted: list[str], exact: bool, normalized: bool
) -> None:
    assert benchmark.score_answer(answer, accepted) == {
        "exact_match": exact,
        "normalized_match": normalized,
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("test_sha256", "0" * 64, "SHA256"),
        ("frozen_at", "2099-01-01T00:00:00+08:00", "future"),
        ("frozen_at", "2026-01-01T00:00:00", "timezone"),
        ("template_version", "other", "metadata mismatch"),
        ("test_used_for_training_or_selection", True, "metadata mismatch"),
        ("category_counts", {"wrong": 3}, "category_counts"),
        ("scoring", {"substring_matching": True}, "scoring metadata"),
    ],
)
def test_rejects_invalid_frozen_manifest_before_generation(
    fixture: dict[str, Any],
    field: str,
    value: Any,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = json.loads(fixture["manifest"].read_text())
    manifest[field] = value
    fixture["manifest"].write_text(json.dumps(manifest))
    monkeypatch.setattr(
        benchmark, "_load_model", lambda *args: pytest.fail("inference")
    )
    with pytest.raises(ValueError, match=message):
        _report(fixture)


def test_rejects_unfrozen_accepted_answer_or_question_metadata(
    fixture: dict[str, Any],
) -> None:
    manifest = json.loads(fixture["manifest"].read_text())
    manifest["samples"][0]["accepted_answers"] = ["other"]
    fixture["manifest"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="accepted_answers"):
        _report(fixture)
    manifest["samples"][0]["accepted_answers"] = ["好。"]
    manifest["samples"][0]["question_sha256"] = "0" * 64
    fixture["manifest"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="question SHA256"):
        _report(fixture)


def test_normalized_overlap_checks_all_exclusion_files(fixture: dict[str, Any]) -> None:
    source = fixture["exclusions"][0]
    _jsonl(source, [_record("overlap", "  你好  ", "不同")])
    with pytest.raises(ValueError, match="Normalized exact question overlap"):
        _report(fixture)


def test_exclusions_cover_training_and_validation_in_full_sft_ancestry(
    fixture: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="actual train SHA256"):
        _report(fixture, exclusion_files=fixture["exclusions"][1:])
    with pytest.raises(ValueError, match="actual validation SHA256"):
        _report(fixture, exclusion_files=fixture["exclusions"][:3])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("template_version", "wrong", "template metadata"),
        ("best_step", 2, "validation-loss best"),
        ("base_checkpoint_sha256", "0" * 64, "base checkpoint SHA256"),
    ],
)
def test_rejects_checkpoint_metadata_mismatch(
    fixture: dict[str, Any], field: str, value: Any, message: str
) -> None:
    path = fixture["models"]["optimized"]
    payload = torch.load(path, weights_only=False)
    payload["extra_state"]["sft"][field] = value
    torch.save(payload, path)
    with pytest.raises(ValueError, match=message):
        _report(fixture)


def test_rejects_different_model_config_before_generation(
    fixture: dict[str, Any],
) -> None:
    path = fixture["models"]["optimized"]
    payload = torch.load(path, weights_only=False)
    payload["config"]["model"]["context_length"] += 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="share tokenizer and model config"):
        _report(fixture)


def test_generated_unk_is_visible_and_never_matches(fixture: dict[str, Any]) -> None:
    path = fixture["models"]["optimized"]
    payload = torch.load(path, weights_only=False)
    tokenizer = fixture["tokenizer"]
    weights = payload["model_state"]["token_embedding.weight"]
    weights[tokenizer.encode("見")[0]].zero_()
    weights[tokenizer.encode("見")[0], tokenizer.unk_id] = 10.0
    torch.save(payload, path)
    report = _report(fixture)
    generated = report["results"][0]["models"]["optimized"]
    assert generated["raw_answer"] == "再見<unk><eos>"
    assert generated["generated_unknown_tokens"] == 1
    assert generated["exact_match"] is False
    assert generated["normalized_match"] is False


@pytest.mark.parametrize("question", ["不存在字", "你" * 32])
def test_rejects_unknown_or_overlong_inputs_without_truncating(
    fixture: dict[str, Any], question: str
) -> None:
    records = [json.loads(line) for line in fixture["test"].read_text().splitlines()]
    records[0]["messages"][0]["content"] = question
    _jsonl(fixture["test"], records)
    _freeze(fixture["test"], fixture["manifest"])
    with pytest.raises(ValueError, match="UNK|exceeds context_length"):
        _report(fixture)


def test_write_protects_every_input_and_checkpoint_ancestor(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    report = _report(fixture)
    protected = [
        *fixture["models"].values(),
        fixture["test"],
        fixture["manifest"],
        *fixture["exclusions"],
    ]
    for path in protected:
        before = path.read_bytes()
        with pytest.raises(ValueError, match="output paths"):
            benchmark.write_benchmark_report(report, path, tmp_path / "result.md")
        assert path.read_bytes() == before
    alias = tmp_path / "hardlink.json"
    alias.hardlink_to(fixture["test"])
    with pytest.raises(ValueError, match="alias"):
        benchmark.write_benchmark_report(report, alias, tmp_path / "result.md")


def test_cli_compares_real_checkpoints_with_independent_fixture(
    fixture: dict[str, Any], tmp_path: Path
) -> None:
    output, markdown = tmp_path / "cli.json", tmp_path / "cli.md"
    command = [sys.executable, "-m", "tinyllm.sft_benchmark"]
    for name, path in fixture["models"].items():
        command += ["--model", f"{name}={path}"]
    for path in fixture["exclusions"]:
        command += ["--exclude-file", str(path)]
    command += [
        "--test-file",
        str(fixture["test"]),
        "--manifest",
        str(fixture["manifest"]),
        "--output",
        str(output),
        "--markdown",
        str(markdown),
        "--device",
        "cpu",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["previous"]["reference_normalized_matches"] == 2
    assert len(json.loads(output.read_text())["results"]) == 3
    assert markdown.exists()


def test_exact_raw_does_not_relax_strict_instructions(fixture: dict[str, Any]) -> None:
    manifest = json.loads(fixture["manifest"].read_text())
    manifest["samples"][1]["scoring_rule"] = "exact_raw"
    fixture["manifest"].write_text(json.dumps(manifest))
    report = _report(fixture)
    generated = report["results"][1]["models"]["previous"]
    assert generated["answer"] == "好。"
    assert generated["normalized_match"] is True
    assert generated["exact_match"] is False
    assert generated["scoring_rule_reference_match"] is False
    assert report["summary"]["previous"]["scoring_rule_reference_matches"] == 1


def test_external_frozen_manifest_hash_locks_accepted_answer_rubric(
    fixture: dict[str, Any],
) -> None:
    digest = benchmark.file_sha256(fixture["manifest"])
    manifest = json.loads(fixture["manifest"].read_text())
    manifest["samples"][0]["accepted_answers"].append("不同。")
    fixture["manifest"].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Frozen manifest SHA256"):
        _report(fixture, expected_manifest_sha256=digest)


def test_main_cli_integrates_named_models_frozen_rubric_and_safe_outputs(
    fixture: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output, markdown = tmp_path / "reports/result.json", tmp_path / "reports/result.md"
    manifest_sha = benchmark.file_sha256(fixture["manifest"])
    args = []
    for name, path in fixture["models"].items():
        args += ["--model", f"{name}={path}"]
    for path in fixture["exclusions"]:
        args += ["--exclude-file", str(path)]
    args += [
        "--test-file",
        str(fixture["test"]),
        "--manifest",
        str(fixture["manifest"]),
        "--manifest-sha256",
        manifest_sha,
        "--output",
        str(output),
        "--markdown",
        str(markdown),
        "--device",
        "cpu",
        "--max-new-tokens",
        "8",
        "--seed",
        "17",
    ]
    protected = [
        *fixture["models"].values(),
        fixture["test"],
        fixture["manifest"],
        *fixture["exclusions"],
    ]
    originals = {path: path.read_bytes() for path in protected}
    benchmark.main(args)
    summary = json.loads(capsys.readouterr().out)
    assert set(summary) == {"previous", "optimized", "base"}
    assert summary["previous"]["reference_normalized_matches"] == 2
    report = json.loads(output.read_text())
    assert report["manifest_sha256"] == manifest_sha
    assert report["settings"]["seed"] == 17
    assert report["settings"]["requested_max_new_tokens"] == 8
    assert len(report["results"]) == 3
    assert "好。&lt;eos&gt;" in markdown.read_text()

    wrong_hash_args = args.copy()
    wrong_hash_args[args.index("--manifest-sha256") + 1] = "0" * 64
    with pytest.raises(ValueError, match="Frozen manifest SHA256"):
        benchmark.main(wrong_hash_args)
    assert json.loads(output.read_text()) == report

    unsafe_output_args = args.copy()
    unsafe_output_args[args.index("--output") + 1] = str(fixture["test"])
    with pytest.raises(ValueError, match="output paths"):
        benchmark.main(unsafe_output_args)
    assert all(path.read_bytes() == original for path, original in originals.items())
    assert json.loads(output.read_text()) == report


@pytest.mark.parametrize("specifications", [["missing-equals"], ["same=a", "same=b"]])
def test_main_rejects_ambiguous_model_arguments_before_touching_files(
    specifications: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = []
    for specification in specifications:
        args += ["--model", specification]
    args += [
        "--test-file",
        str(tmp_path / "unavailable.jsonl"),
        "--manifest",
        str(tmp_path / "unavailable-manifest.json"),
        "--output",
        str(tmp_path / "result.json"),
        "--markdown",
        str(tmp_path / "result.md"),
    ]
    with pytest.raises(SystemExit) as error:
        benchmark.main(args)
    assert error.value.code == 2
    assert "unique NAME=CHECKPOINT" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
