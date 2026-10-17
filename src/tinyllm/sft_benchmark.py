"""Audit and compare frozen, independent single-turn short-QA test questions.

This command never selects a checkpoint or changes a model. Every answer comes
from the checkpoint through the ordinary autoregressive generation path.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tinyllm.checkpoint import load_checkpoint
from tinyllm.runtime import select_device
from tinyllm.sft_data import (
    TEMPLATE_VERSION,
    encode_conversations,
    read_conversations,
    render_prompt,
)
from tinyllm.sft_evaluate import _generate_answer, _load_model

NORMALIZATION = "NFKC + strip + remove trailing Chinese/ASCII full stops"
NORMALIZATION_ALGORITHM = "unicodedata.normalize('NFKC', text).strip().rstrip('。.')"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MODEL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")


def file_sha256(path: str | Path) -> str:
    """Hash the exact bytes used for this evaluation."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_answer(answer: str) -> str:
    """Apply only the frozen rubric's Unicode/edge/full-stop normalization."""

    return unicodedata.normalize("NFKC", answer).strip().rstrip("。.")


def normalized_question(question: str) -> str:
    """Canonicalize exact duplicate questions, including case and whitespace."""

    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def score_answer(answer: str, accepted_answers: Sequence[str]) -> dict[str, bool]:
    """Compare whole strings only; a correct substring is never sufficient."""

    return {
        "exact_match": answer in accepted_answers,
        "normalized_match": normalized_answer(answer)
        in {normalized_answer(reference) for reference in accepted_answers},
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate manifest JSON field: {key!r}")
        value[key] = item
    return value


def _hash_field(value: object, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA256 hex digest")
    return value


def read_frozen_test(
    test_file: str | Path, manifest_file: str | Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify the frozen data, per-question identity, category and scoring rubric."""

    test_path, manifest_path = Path(test_file), Path(manifest_file)
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported frozen test manifest schema_version")
    required = {
        "schema_version",
        "frozen_at",
        "test_sha256",
        "template_version",
        "category_counts",
        "scoring",
        "purpose",
        "test_used_for_training_or_selection",
        "samples",
    }
    if not required <= manifest.keys():
        raise ValueError("Frozen test manifest metadata is incomplete")
    if (
        manifest["purpose"] != "independent_final_test"
        or manifest["test_used_for_training_or_selection"] is not False
        or manifest["template_version"] != TEMPLATE_VERSION
    ):
        raise ValueError("Frozen test manifest independence/template metadata mismatch")
    frozen_at = manifest["frozen_at"]
    if not isinstance(frozen_at, str):
        raise ValueError("Manifest frozen_at must be a timezone-aware ISO timestamp")
    try:
        frozen = datetime.fromisoformat(frozen_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Manifest frozen_at must be an ISO timestamp") from exc
    if frozen.tzinfo is None or frozen > datetime.now(timezone.utc):
        raise ValueError("Manifest frozen_at must have a timezone and not be future")
    if _hash_field(manifest["test_sha256"], "test_sha256") != file_sha256(test_path):
        raise ValueError("Frozen test SHA256 does not match test data")
    scoring = manifest["scoring"]
    # Descriptive rubric notes are permitted; the normative matching contract
    # stays fixed and the externally supplied manifest SHA pins all annotations.
    if (
        not isinstance(scoring, dict)
        or scoring.get("normalization") != NORMALIZATION
        or scoring.get("accepted_answers_frozen") is not True
        or scoring.get("substring_matching") is not False
        or scoring.get("normalization_algorithm", NORMALIZATION_ALGORITHM)
        != NORMALIZATION_ALGORITHM
    ):
        raise ValueError("Frozen test scoring metadata mismatch")
    records = read_conversations(test_path)
    samples = manifest["samples"]
    if not isinstance(samples, list) or len(samples) != len(records):
        raise ValueError("Manifest samples must cover every test record in order")
    counts: Counter[str] = Counter()
    questions: set[str] = set()
    for record, sample in zip(records, samples, strict=True):
        if not isinstance(sample, dict):
            raise ValueError("Manifest sample metadata must be an object")
        sample_id = record["id"]
        question = record["messages"][0]["content"]
        reference = record["messages"][1]["content"]
        if sample.get("id") != sample_id:
            raise ValueError("Manifest sample ids/order mismatch")
        expected = hashlib.sha256(question.encode("utf-8")).hexdigest()
        if sample.get("question_sha256") != expected:
            raise ValueError(f"Frozen question SHA256 mismatch: {sample_id}")
        category = sample.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"Missing test category: {sample_id}")
        accepted = sample.get("accepted_answers")
        if (
            not isinstance(accepted, list)
            or not accepted
            or any(
                not isinstance(answer, str) or not answer.strip() for answer in accepted
            )
            or len(set(accepted)) != len(accepted)
            or reference not in accepted
        ):
            raise ValueError(f"Invalid frozen accepted_answers: {sample_id}")
        if sample.get("scoring_rule") not in {
            "exact_raw",
            "exact_normalized",
            "manual_semantic",
        }:
            raise ValueError(f"Unknown frozen scoring_rule: {sample_id}")
        if sample["scoring_rule"] == "manual_semantic" and (
            not isinstance(sample.get("semantic_criterion"), str)
            or not sample["semantic_criterion"].strip()
        ):
            raise ValueError(
                f"manual_semantic requires semantic_criterion: {sample_id}"
            )
        normalized = normalized_question(question)
        if normalized in questions:
            raise ValueError(
                f"Duplicate normalized question inside frozen test: {sample_id}"
            )
        questions.add(normalized)
        counts[category] += 1
    if manifest["category_counts"] != dict(counts):
        raise ValueError("Frozen test category_counts mismatch")
    return records, manifest


def _read_exclusions(
    exclusion_files: Sequence[str | Path], records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    questions = {
        normalized_question(record["messages"][0]["content"]): record["id"]
        for record in records
    }
    exclusions: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for source in exclusion_files:
        path = Path(source).resolve()
        if path in seen:
            raise ValueError("Duplicate --exclude-file path")
        seen.add(path)
        digest = file_sha256(path)
        excluded_records = read_conversations(path)
        for record in excluded_records:
            question = normalized_question(record["messages"][0]["content"])
            if question in questions:
                raise ValueError(
                    "Normalized exact question overlap across test/exclusion splits: "
                    f"test id={questions[question]!r}, excluded file={path}"
                )
        exclusions.append(
            {"path": str(path), "sha256": digest, "examples": len(excluded_records)}
        )
    return exclusions


def _checkpoint_provenance(
    path: Path,
    exclusions: list[dict[str, Any]],
    cache: dict[Path, tuple[dict[str, Any], str]],
    *,
    selected: bool = True,
    visited: frozenset[Path] = frozenset(),
) -> list[dict[str, Any]]:
    if path in visited:
        raise ValueError("Checkpoint SFT ancestry contains a cycle")
    if path not in cache:
        digest = file_sha256(path)
        payload = load_checkpoint(path, map_location="cpu")
        if file_sha256(path) != digest:
            raise ValueError("Checkpoint changed while loading")
        cache[path] = payload, digest
    payload, digest = cache[path]
    extra = payload.get("extra_state", {})
    metadata = extra.get("sft") if isinstance(extra, dict) else None
    if metadata is None:
        if "sft" in str(payload.get("config", {}).get("name", "")).casefold():
            raise ValueError("SFT checkpoint is missing dialogue metadata")
        return [{"path": str(path), "sha256": digest, "stage": "pretraining"}]
    if (
        not isinstance(metadata, dict)
        or metadata.get("template_version") != TEMPLATE_VERSION
    ):
        raise ValueError("Checkpoint SFT template metadata mismatch")
    available = {item["sha256"]: item["path"] for item in exclusions}
    sources: dict[str, str] = {}
    for split in ("train", "validation"):
        fingerprint = _hash_field(
            metadata.get(f"{split}_fingerprint"), f"SFT {split}_fingerprint"
        )
        if fingerprint not in available:
            raise ValueError(
                f"--exclude-file must cover checkpoint's actual {split} SHA256"
            )
        sources[f"{split}_sha256"] = fingerprint
        sources[f"{split}_file"] = available[fingerprint]
    if metadata.get(
        "selection_metric", "assistant_token_weighted_validation_loss"
    ) not in {
        "assistant_token_weighted_validation_loss",
        "assistant_example_mean_validation_loss",
    }:
        raise ValueError(
            "SFT checkpoint selection_metric must use its own validation loss"
        )
    step, best_step = payload.get("step"), metadata.get("best_step")
    if not isinstance(best_step, int) or isinstance(best_step, bool) or best_step < 0:
        raise ValueError("SFT checkpoint best_step metadata missing or invalid")
    if selected and step != best_step:
        raise ValueError(
            "SFT checkpoint was not its own validation-loss best checkpoint"
        )
    loss = payload.get("best_validation_loss")
    if not isinstance(loss, (float, int)) or not math.isfinite(loss):
        raise ValueError("SFT checkpoint requires finite saved validation loss")
    ancestor_path = metadata.get("base_checkpoint")
    if not isinstance(ancestor_path, str) or not ancestor_path:
        raise ValueError("SFT checkpoint base_checkpoint provenance is missing")
    ancestor = Path(ancestor_path).resolve()
    expected_sha = _hash_field(
        metadata.get("base_checkpoint_sha256"), "base_checkpoint_sha256"
    )
    ancestry = _checkpoint_provenance(
        ancestor, exclusions, cache, selected=False, visited=visited | {path}
    )
    if cache[ancestor][1] != expected_sha:
        raise ValueError("SFT base checkpoint SHA256 provenance mismatch")
    return [
        {
            "path": str(path),
            "sha256": digest,
            "stage": "sft",
            "step": step,
            "best_step": best_step,
            "saved_best_validation_loss": loss,
            "selection_metric": metadata.get(
                "selection_metric", "assistant_token_weighted_validation_loss"
            ),
            "test_used_for_training_or_selection": False,
            **sources,
        },
        *ancestry,
    ]


def _summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    count = len(rows)
    exact = sum(row["models"][name]["exact_match"] for row in rows)
    normalized = sum(row["models"][name]["normalized_match"] for row in rows)
    return {
        "examples": count,
        "reference_exact_matches": exact,
        "reference_exact_match_rate": exact / count if count else None,
        "reference_normalized_matches": normalized,
        "reference_normalized_match_rate": normalized / count if count else None,
        "scoring_rule_reference_matches": sum(
            row["models"][name]["scoring_rule_reference_match"] for row in rows
        ),
        "eos_stops": sum(row["models"][name]["eos_stopped"] for row in rows),
        "generated_unknown_tokens": sum(
            row["models"][name]["generated_unknown_tokens"] for row in rows
        ),
        "context_budget_limited_examples": sum(
            row["models"][name]["context_budget_limited"] for row in rows
        ),
        "manual_semantic_examples": sum(
            row["scoring_rule"] == "manual_semantic" for row in rows
        ),
        "prompt_truncation_rate": 0.0 if count else None,
    }


def build_benchmark_report(
    models: Mapping[str, str | Path],
    test_file: str | Path,
    manifest_file: str | Path,
    *,
    exclusion_files: Sequence[str | Path] = (),
    device_name: str = "auto",
    max_new_tokens: int = 32,
    seed: int = 1337,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Audit all provenance first, then load each evaluated model once for all tests."""

    if not models or any(_MODEL_NAME.fullmatch(name) is None for name in models):
        raise ValueError("Models need unique nonempty ASCII names")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    test_path, manifest_path = Path(test_file).resolve(), Path(manifest_file).resolve()
    test_sha, manifest_sha = file_sha256(test_path), file_sha256(manifest_path)
    if expected_manifest_sha256 is not None and (
        _hash_field(expected_manifest_sha256, "expected_manifest_sha256")
        != manifest_sha
    ):
        raise ValueError("Frozen manifest SHA256 does not match expected manifest")
    records, manifest = read_frozen_test(test_path, manifest_path)
    if file_sha256(test_path) != test_sha or file_sha256(manifest_path) != manifest_sha:
        raise ValueError("Frozen test or manifest changed while reading")
    exclusions = _read_exclusions(exclusion_files, records)
    cache: dict[Path, tuple[dict[str, Any], str]] = {}
    provenance: dict[str, Any] = {}
    for name, source in models.items():
        path = Path(source).resolve()
        ancestry = _checkpoint_provenance(path, exclusions, cache)
        provenance[name] = {
            "path": str(path),
            "sha256": cache[path][1],
            "step": cache[path][0]["step"],
            "ancestry": ancestry,
            "checkpoint_selection": "own validation loss"
            if ancestry[0]["stage"] == "sft"
            else "fixed pretraining checkpoint",
            "test_used_for_training_or_selection": False,
        }
    rows = [
        {
            "id": record["id"],
            "question": record["messages"][0]["content"],
            "reference": record["messages"][1]["content"],
            **sample,
            "models": {},
        }
        for record, sample in zip(records, manifest["samples"], strict=True)
    ]
    device = select_device(device_name)
    tokenizer_state: dict[str, Any] | None = None
    model_state: dict[str, Any] | None = None
    context_length: int | None = None
    tokenizer_fingerprint: str | None = None
    # Validate all evaluated checkpoints before performing any final-test inference.
    for name in models:
        payload = cache[Path(models[name]).resolve()][0]
        if tokenizer_state is None:
            tokenizer_state = payload["tokenizer"]
            model_state = payload["config"]["model"]
        elif (
            payload["tokenizer"] != tokenizer_state
            or payload["config"]["model"] != model_state
        ):
            raise ValueError(
                "All benchmark models must share tokenizer and model config"
            )
    for name in models:
        path = Path(models[name]).resolve()
        payload = cache[path][0]
        model, tokenizer, config = _load_model(payload, device)
        context_length = config.model.context_length
        tokenizer_fingerprint = payload["tokenizer_fingerprint"]
        encode_conversations(records, tokenizer, context_length)
        for row in rows:
            for accepted in row["accepted_answers"]:
                ids = tokenizer.encode(accepted)
                if tokenizer.unk_id is not None and tokenizer.unk_id in ids:
                    raise ValueError(
                        f"Frozen accepted answer contains UNK: {row['id']}"
                    )
            generated = _generate_answer(
                model,
                tokenizer,
                row["question"],
                context_length=context_length,
                max_new_tokens=max_new_tokens,
                device=device,
                seed=seed,
            )
            matching = score_answer(generated["answer"], row["accepted_answers"])
            row["models"][name] = {
                **generated,
                **matching,
                "scoring_rule_reference_match": matching[
                    "exact_match"
                    if row["scoring_rule"] == "exact_raw"
                    else "normalized_match"
                ],
                "input_unknown_tokens": 0,
                "complete_prompt": render_prompt(row["question"]),
            }
        del model
    for path, (_, digest) in cache.items():
        if file_sha256(path) != digest:
            raise ValueError("Checkpoint changed during frozen-test evaluation")
    if file_sha256(test_path) != test_sha or file_sha256(manifest_path) != manifest_sha:
        raise ValueError("Frozen test or manifest changed during evaluation")
    for exclusion in exclusions:
        if file_sha256(exclusion["path"]) != exclusion["sha256"]:
            raise ValueError("Exclusion file changed during evaluation")
    return {
        "format_version": 1,
        "scope": "Frozen independent single-turn short-QA reference matching",
        "limitations": [
            "Reference exact and normalized matching are not general "
            "dialogue accuracy.",
            "manual_semantic rows have conservative automatic reference matching "
            "only; no semantic judge was applied.",
            "Independence audit rejects normalized exact question overlap; it does "
            "not establish unseen-template or unseen-intent generalization.",
            "Every model checkpoint was fixed before this benchmark; test answers "
            "must not be used to select a checkpoint or tune another run.",
        ],
        "template_version": TEMPLATE_VERSION,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_file": str(test_path),
        "test_sha256": test_sha,
        "manifest_file": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "frozen_at": manifest["frozen_at"],
        "scoring": manifest["scoring"],
        "exclusions": exclusions,
        "independence_audit": {
            "normalized_exact_question_overlap": 0,
            "all_sft_train_and_selection_validation_files_covered": True,
            "sft_ancestry_checked": True,
            "test_used_for_training_or_selection": False,
        },
        "settings": {
            "device": str(device),
            "seed": seed,
            "decoding": "greedy",
            "temperature": 1.0,
            "top_k": None,
            "top_p": None,
            "add_bos": False,
            "context_length": context_length,
            "requested_max_new_tokens": max_new_tokens,
            "input_unknown_tokens": 0,
            "prompt_truncated": False,
            "generation_budget_policy": (
                "min(requested_limit, context_length - complete_prompt_tokens)"
            ),
            "tokenizer_fingerprint": tokenizer_fingerprint,
        },
        "models": provenance,
        "summary": {name: _summary(rows, name) for name in models},
        "categories": {
            category: {
                name: _summary(
                    [row for row in rows if row["category"] == category], name
                )
                for name in models
            }
            for category in manifest["category_counts"]
        },
        "results": rows,
    }


def _cell(value: object) -> str:
    return html.escape(str(value)).replace("|", "\\|").replace("\n", "<br>")


def render_markdown(report: dict[str, Any]) -> str:
    """Render every reference and real output, including visible special tokens."""

    names = list(report["models"])
    lines = [
        "# TinyLLM 独立短问答测试",
        "",
        "以下为冻结短问答题的参考答案匹配，不代表通用对话准确率。",
        "检查点均依据各自验证集选定；本测试不参与训练或检查点选择。",
        "规范化仅执行 NFKC、首尾空白移除、末端中英文句号移除；"
        "只匹配冻结的整条 accepted_answers，不使用子串。",
        "exact_raw 严格指令按原始输出判定；manual_semantic 题仅给出"
        "保守的参考匹配，不自动判断语义。",
        "独立性检查覆盖所有 SFT 祖先的训练/选模验证 QA 文件，"
        "拒绝规范化后完全相同的问题；这不证明未见模板或意图泛化。",
        "",
        f"- 题目冻结时间：{report['frozen_at']}",
        f"- 测试 SHA256：`{report['test_sha256']}`",
        f"- 清单 SHA256：`{report['manifest_sha256']}`",
        f"- 输入 UNK：0；完整问题截断：0；greedy，seed={report['settings']['seed']}",
        "- 逐题生成预算=min(请求上限, 上下文长度−完整问题模板长度)，EOS 提前停止。",
        "",
        "| 模型 | Step | SHA256 |",
        "| --- | ---: | --- |",
    ]
    for name in names:
        model = report["models"][name]
        lines.append(f"| {_cell(name)} | {model['step']} | `{model['sha256']}` |")
    lines += [
        "",
        "| 类别 | 模型 | 题数 | 逐字匹配 | 规范化匹配 | "
        "按冻结规则匹配 | EOS停止 | 输出UNK |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category, metrics in [
        ("总计", report["summary"]),
        *report["categories"].items(),
    ]:
        for name in names:
            values = metrics[name]
            lines.append(
                "| "
                + " | ".join(
                    _cell(value)
                    for value in (
                        category,
                        name,
                        values["examples"],
                        values["reference_exact_matches"],
                        values["reference_normalized_matches"],
                        values["scoring_rule_reference_matches"],
                        values["eos_stops"],
                        values["generated_unknown_tokens"],
                    )
                )
                + " |"
            )
    lines += [
        "",
        "## 全部逐题输出",
        "",
        "| ID / 类别 / 问题 | 冻结可接受答案 | 模型 | 真实输出（含特殊词元） "
        "| token IDs | 逐字 / 规范化 | 停止 / 预算 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["results"]:
        for name in names:
            result = row["models"][name]
            lines.append(
                "| "
                + " | ".join(
                    _cell(value)
                    for value in (
                        f"{row['id']} / {row['category']} / "
                        f"{row['scoring_rule']} / {row['question']}",
                        json.dumps(row["accepted_answers"], ensure_ascii=False),
                        name,
                        result["raw_answer"] or "（空）",
                        result["new_token_ids"],
                        f"{result['exact_match']} / {result['normalized_match']}",
                        f"{result['stop_reason']} / {result['max_new_tokens']}",
                    )
                )
                + " |"
            )
    lines += [
        "",
        "`<eos>`、`<unk>` 等特殊词元保留可见；JSON 保存全部原始 token、"
        "每题预算、匹配结果及文件溯源。",
        "",
    ]
    return "\n".join(lines)


def write_benchmark_report(
    report: dict[str, Any], output_path: str | Path, markdown_path: str | Path
) -> None:
    """Protect all checkpoints, their ancestors and dataset inputs from overwrite."""

    destinations = [Path(output_path).resolve(), Path(markdown_path).resolve()]
    protected = {Path(report[key]).resolve() for key in ("test_file", "manifest_file")}
    protected.update(Path(item["path"]).resolve() for item in report["exclusions"])
    for model in report["models"].values():
        protected.update(Path(item["path"]).resolve() for item in model["ancestry"])
    if (
        len(set(destinations)) != 2
        or set(destinations) & protected
        or (
            all(path.exists() for path in destinations)
            and destinations[0].samefile(destinations[1])
        )
    ):
        raise ValueError("Report output paths must differ from each other and inputs")
    for destination in destinations:
        if destination.exists() and any(
            destination.samefile(source) for source in protected if source.exists()
        ):
            raise ValueError("Report output paths must not alias protected inputs")
    contents = [
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        render_markdown(report),
    ]
    for destination, content in zip(destinations, contents, strict=True):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="append", required=True, metavar="NAME=CHECKPOINT"
    )
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--manifest-sha256", help="Expected externally frozen rubric SHA256"
    )
    parser.add_argument("--exclude-file", action="append", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", required=True)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    models: dict[str, str] = {}
    for specification in args.model:
        name, separator, checkpoint = specification.partition("=")
        if (
            not separator
            or not checkpoint
            or _MODEL_NAME.fullmatch(name) is None
            or name in models
        ):
            parser.error("--model requires a unique NAME=CHECKPOINT")
        models[name] = checkpoint
    report = build_benchmark_report(
        models,
        args.test_file,
        args.manifest,
        exclusion_files=args.exclude_file,
        device_name=args.device,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        expected_manifest_sha256=args.manifest_sha256,
    )
    write_benchmark_report(report, args.output, args.markdown)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
