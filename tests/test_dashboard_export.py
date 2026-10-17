from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_dashboard.py"
SPEC = importlib.util.spec_from_file_location("dashboard_export", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_corpus_identity_rejects_same_length_modified_text(tmp_path: Path) -> None:
    corpus_file = tmp_path / "data" / "sample.txt"
    corpus_file.parent.mkdir(parents=True)
    corpus_file.write_text("a" * 100, encoding="utf-8")
    tokenizer = {"tokens": ["<bos>", "<eos>", "<unk>", "a"]}
    identity = {
        "train_sources": [
            {"bytes": 100, "sha256": hashlib.sha256(b"a" * 100).hexdigest()}
        ],
        "validation_sources": [],
    }
    fingerprint = exporter.canonical_hash(identity)
    run_dir = tmp_path / "run"
    write_json(run_dir / "char-tokenizer.json", tokenizer)
    write_json(
        run_dir / "token-cache" / fingerprint / "manifest.json",
        {"identity": identity},
    )
    result = {
        "run_start": {
            "data_fingerprint": fingerprint,
            "tokenizer_fingerprint": exporter.canonical_hash(tokenizer),
            "train_tokens": 91,
            "validation_tokens": 11,
            "effective_config": {
                "tokenizer": {"type": "char"},
                "data": {
                    "cleaning": "none",
                    "train_files": ["/old/machine/corpus.txt"],
                    "validation_files": [],
                    "encoding": "utf-8",
                    "validation_fraction": 0.1,
                    "add_eos_between_documents": True,
                },
                "model": {"context_length": 4, "vocab_size": 4},
                "training": {"batch_size": 8, "eval_batches": 5},
            },
        }
    }
    corpus = exporter.build_corpus(tmp_path, run_dir, result)
    assert corpus["trainText"] == "a" * 90
    assert corpus["validationText"] == "a" * 10
    assert corpus["validationTokens"] == 11
    assert corpus["validationTargets"] == 8

    corpus_file.write_text("a" * 99 + "b", encoding="utf-8")
    with pytest.raises(ValueError, match="corpus no longer matches"):
        exporter.build_corpus(tmp_path, run_dir, result)


def test_longest_match_counts_contiguous_characters_and_keeps_repeats() -> None:
    assert exporter.longest_training_match("abcXdef", "abcYdef") == 3
    assert exporter.longest_training_match("", "abc") == 0
    assert exporter.longest_training_match("a" * 250, "z" + "a" * 300) == 250


def test_memorization_audit_detects_disagreement() -> None:
    run = {
        "samples": [
            {
                "checkpoint": "latest",
                "prompt": "prompt",
                "newText": "abc",
                "matchedTrainingCharacters": 2,
            }
        ]
    }
    audit = [
        {
            "prompt": "prompt",
            "generated_characters": 3,
            "longest_training_match_characters": 3,
            "entire_output_in_training_text": True,
        }
    ]
    with pytest.raises(ValueError, match="memorization audit"):
        exporter.verify_memorization(run, audit)


def test_missing_evidence_fails_instead_of_creating_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Recorded experiment input is missing"):
        exporter.build_snapshot(tmp_path)


def test_committed_snapshot_is_portable_and_preserves_recorded_evidence() -> None:
    path = SCRIPT.parents[1] / "web" / "public" / "data" / "experiments.json"
    serialized = path.read_text(encoding="utf-8")
    snapshot = json.loads(serialized)
    assert set(snapshot) == {"schemaVersion", "source", "corpus", "runs"}
    assert snapshot["schemaVersion"] == 1
    assert snapshot["source"] == "recorded"
    assert "/Users/" not in serialized
    assert '"time"' not in serialized
    assert snapshot["corpus"]["validationTargets"] == 128
    assert (
        snapshot["corpus"]["trainText"] + snapshot["corpus"]["validationText"]
        == snapshot["corpus"]["text"]
    )
    small, expanded = snapshot["runs"]
    assert (small["parameters"], expanded["parameters"]) == (130176, 3279872)
    assert (small["bestStep"], expanded["bestStep"]) == (150, 50)
    assert "beforeTraining" in small and "beforeTraining" not in expanded
    for run in snapshot["runs"]:
        assert sum(run["parameterGroups"].values()) == run["parameters"]
        assert len(run["training"]) == 51
        assert len(run["validation"]) == 11
        assert run["training"][-1]["tokensSeen"] == 256000
        assert run["finalValidationLoss"] == run["validation"][-1]["loss"]
        assert [point["step"] for point in run["validation"] if point["isBest"]] == [
            run["bestStep"]
        ]
    latest = [
        sample for sample in expanded["samples"] if sample["checkpoint"] == "latest"
    ]
    assert len(latest) == 3
    assert all(sample["matchedTrainingCharacters"] == 80 for sample in latest)
