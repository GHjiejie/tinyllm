"""Export the two recorded TinyGPT experiments for the React dashboard.

This is a snapshot exporter, not a training or inference server. It reads local,
ignored experiment artifacts and emits only portable, explicitly selected data.
No PyTorch installation is needed to run it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RECORDED_RUNS = (
    ("small", "TinyGPT · 初始模型", "初始模型", "tiny-gpt-smoke-2026-10-18-8b41ed3a"),
    (
        "expanded",
        "TinyGPT · 扩大模型",
        "扩大模型",
        "tiny-gpt-medium-smoke-2026-10-18-0d08dbaf",
    ),
)
MODEL_FIELDS = (
    "n_layers",
    "d_model",
    "n_heads",
    "d_ff",
    "context_length",
    "vocab_size",
)
TRAINING_FIELDS = (
    "batch_size",
    "max_steps",
    "learning_rate",
    "min_learning_rate",
    "warmup_steps",
    "weight_decay",
    "gradient_clip",
)


def read_json(path: Path) -> Any:
    """Fail clearly when evidence is absent, instead of inventing demo data."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Recorded experiment input is missing: {path}"
        ) from exc


def canonical_hash(value: Any) -> str:
    serialized = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def build_corpus(root: Path, run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Reproduce the recorded character split and verify its source identity.

    Validation uses complete, non-overlapping context windows. Its final partial
    window is not evaluated, so validationTargets differs from validationTokens.
    """
    start = result["run_start"]
    config = start["effective_config"]
    data_config = config["data"]
    if (
        config["tokenizer"]["type"] != "char"
        or data_config["cleaning"] != "none"
        or len(data_config["train_files"]) != 1
        or data_config["validation_files"]
    ):
        raise ValueError(
            "This exporter supports the recorded single-document char runs"
        )

    corpus_bytes = (root / "data" / "sample.txt").read_bytes()
    text = corpus_bytes.decode(data_config["encoding"])
    fingerprint = start["data_fingerprint"]
    manifest = read_json(run_dir / "token-cache" / fingerprint / "manifest.json")
    identity = manifest["identity"]
    source = {
        "bytes": len(corpus_bytes),
        "sha256": hashlib.sha256(corpus_bytes).hexdigest(),
    }
    if (
        canonical_hash(identity) != fingerprint
        or identity["train_sources"] != [source]
        or identity["validation_sources"]
    ):
        raise ValueError(
            "Bundled corpus no longer matches the recorded data fingerprint"
        )
    tokenizer = read_json(run_dir / "char-tokenizer.json")
    if canonical_hash(tokenizer) != start["tokenizer_fingerprint"]:
        raise ValueError(
            "Tokenizer no longer matches the recorded tokenizer fingerprint"
        )

    split_at = int(len(text) * (1.0 - data_config["validation_fraction"]))
    split_at = min(max(split_at, 1), len(text) - 1)
    train_text, validation_text = text[:split_at], text[split_at:]
    eos_count = int(data_config["add_eos_between_documents"])
    if (
        len(train_text) + eos_count != start["train_tokens"]
        or len(validation_text) + eos_count != start["validation_tokens"]
        or len(tokenizer["tokens"]) != config["model"]["vocab_size"]
    ):
        raise ValueError("Recorded token counts are inconsistent with the corpus split")
    context = config["model"]["context_length"]
    windows = (start["validation_tokens"] - 1) // context
    max_windows = config["training"]["batch_size"] * config["training"]["eval_batches"]
    return {
        "text": text,
        "trainText": train_text,
        "validationText": validation_text,
        "trainTokens": start["train_tokens"],
        "validationTokens": start["validation_tokens"],
        "vocabSize": config["model"]["vocab_size"],
        "validationTargets": min(windows, max_windows) * context,
    }


def longest_training_match(new_text: str, train_text: str) -> int:
    """Count the longest contiguous generated substring found in training text."""
    return (
        SequenceMatcher(None, new_text, train_text, autojunk=False)
        .find_longest_match()
        .size
    )


def export_run(
    result: dict[str, Any],
    *,
    run_id: str,
    name: str,
    short_name: str,
    train_text: str,
) -> dict[str, Any]:
    start = result["run_start"]
    config = start["effective_config"]
    best_step = result["evaluation"]["best"]["step"]
    training = [
        {
            "step": entry["step"],
            "loss": entry["loss"],
            "perplexity": entry["perplexity"],
            "learningRate": entry["learning_rate"],
            "gradientNorm": entry["gradient_norm"],
            "tokensPerSecond": entry["tokens_per_second"],
            "tokensSeen": entry["tokens_seen"],
            "memoryBytes": entry["device_memory_bytes"],
        }
        for entry in result["training"]
    ]
    validation = [
        {
            "step": entry["step"],
            "loss": entry["loss"],
            "perplexity": entry["perplexity"],
            "isBest": entry["step"] == best_step,
        }
        for entry in result["validation"]
    ]
    samples = []
    for sample in result["samples"]:
        generated = sample["result"]
        samples.append(
            {
                "checkpoint": sample["checkpoint"],
                "step": sample["step"],
                "prompt": sample["prompt"],
                "text": generated["text"],
                "newText": generated["new_text"],
                "newTokenCount": len(generated["new_token_ids"]),
                "usedKvCache": generated["used_kv_cache"],
                "cacheBytes": generated["peak_kv_cache_bytes"],
                "matchedTrainingCharacters": longest_training_match(
                    generated["new_text"], train_text
                ),
            }
        )
    run = {
        "id": run_id,
        "name": name,
        "shortName": short_name,
        "parameters": start["parameters"]["total"],
        "parameterGroups": start["parameters"]["by_module"],
        "model": {field: config["model"][field] for field in MODEL_FIELDS},
        "trainingConfig": {
            **{field: config["training"][field] for field in TRAINING_FIELDS},
            "seed": config["seed"],
        },
        "device": start["device"],
        "dtype": start["dtype"],
        "durationSeconds": result["run_end"]["wall_clock_seconds"],
        "dataFingerprint": start["data_fingerprint"],
        "tokenizerFingerprint": start["tokenizer_fingerprint"],
        "training": training,
        "validation": validation,
        "bestStep": best_step,
        "bestValidationLoss": result["evaluation"]["best"]["validation_loss"],
        "finalValidationLoss": result["evaluation"]["latest"]["validation_loss"],
        "samples": samples,
    }
    if "before_training" in result:
        before = result["before_training"]
        run["beforeTraining"] = {
            "prompt": before["prompt"],
            "text": before["generation"]["text"],
            "validationLoss": before["validation_loss"],
        }
    return run


def verify_memorization(run: dict[str, Any], recorded: list[dict[str, Any]]) -> None:
    """Cross-check derived matches against the original memorization audit."""
    latest = {
        sample["prompt"]: sample
        for sample in run["samples"]
        if sample["checkpoint"] == "latest"
    }
    for check in recorded:
        sample = latest[check["prompt"]]
        if (
            sample["matchedTrainingCharacters"]
            != check["longest_training_match_characters"]
            or len(sample["newText"]) != check["generated_characters"]
            or (sample["matchedTrainingCharacters"] == len(sample["newText"]))
            != check["entire_output_in_training_text"]
        ):
            raise ValueError(
                "Derived training matches disagree with memorization audit"
            )


def build_snapshot(root: Path = ROOT) -> dict[str, Any]:
    corpus = None
    runs = []
    fingerprints = set()
    for run_id, name, short_name, directory in RECORDED_RUNS:
        run_dir = root / "artifacts" / "runs" / directory
        result = read_json(run_dir / "results.json")
        current_corpus = build_corpus(root, run_dir, result)
        if corpus is not None and current_corpus != corpus:
            raise ValueError(
                "Recorded experiments use different corpora or validation windows"
            )
        corpus = current_corpus
        fingerprints.add(result["run_start"]["data_fingerprint"])
        if run_id == "small":
            before = read_json(run_dir / "before-training.json")
            if before != result["before_training"]:
                raise ValueError("Before-training evidence disagrees with results.json")
        run = export_run(
            result,
            run_id=run_id,
            name=name,
            short_name=short_name,
            train_text=corpus["trainText"],
        )
        if run_id == "expanded":
            verify_memorization(run, read_json(run_dir / "memorization-check.json"))
        runs.append(run)
    if len(fingerprints) != 1:
        raise ValueError("Recorded experiments have different data fingerprints")
    return {"schemaVersion": 1, "source": "recorded", "corpus": corpus, "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "web" / "public" / "data" / "experiments.json",
    )
    args = parser.parse_args()
    try:
        snapshot = build_snapshot()
        serialized = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Dashboard export failed: {exc}\n")
    print(f"Exported {len(snapshot['runs'])} recorded experiments to {args.output}")


if __name__ == "__main__":
    main()
