"""Read-only training lifecycle records and bounded local SFT inference.

No checkpoint is deserialized while collecting the dashboard: all numbers come
from JSON/JSONL records, source text, and checkpoint existence checks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PRETRAIN = "artifacts/live-runs/run-7b2cf310a73a"
SFT_RUNS = (
    ("sft-initial", "初版短问答", "first-run", "pretrain", "short-qa"),
    ("sft-balanced", "对照问答与均衡损失", "v2-balanced", "sft-initial", "short-qa-v2"),
    (
        "sft-instructions",
        "自然指令与短答",
        "v3-instructions",
        "sft-balanced",
        "short-qa-v3",
    ),
)
CHAT_REGISTRY = {
    run_id: (f"artifacts/sft-short-qa/{directory}/checkpoints/best.pt", title)
    for run_id, title, directory, _, _ in SFT_RUNS
}
CATEGORY_NAMES = {
    "greeting_politeness_identity": "问候、礼貌与身份",
    "daily_relevance": "日常问题相关性",
    "common_knowledge": "基础常识",
    "word_relations": "词义关系",
    "strict_instruction": "短指令遵循",
    "entity_extraction": "实体提取",
    "negation_relations": "否定与关系",
    "arithmetic": "基础算术",
    "ordering": "顺序与比较",
    "capability_boundary": "能力边界",
}
_CHAT_SLOT = threading.BoundedSemaphore(1)
CHAT_TIMEOUT = 45


class LifecycleError(ValueError):
    """An expected local lifecycle request failure with an HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


class _Records:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.warnings: list[str] = []

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def object(self, value: Any, label: str) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        self.warn(f"忽略结构无效的对象：{label}")
        return {}

    def json(self, relative: str, *, optional: bool = False) -> dict[str, Any]:
        try:
            value = json.loads((self.root / relative).read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("expected object")
            return value
        except (OSError, ValueError, UnicodeError):
            if not optional:
                self.warn(f"记录缺失或不可读取：{relative}")
            return {}

    def lines(self, relative: str) -> list[dict[str, Any]]:
        try:
            lines = (self.root / relative).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            self.warn(f"记录缺失或不可读取：{relative}")
            return []
        result = []
        for index, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("expected object")
                result.append(value)
            except ValueError:
                # A worker can be midway through its last append during refresh.
                self.warn(f"忽略未完成或无效的 JSONL 行：{relative}:{index}")
        return result

    def text(self, relative: str) -> str | None:
        try:
            return (self.root / relative).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            self.warn(f"语料缺失或不可读取：{relative}")
            return None


def _run(
    records: _Records,
    run_id: str,
    title: str,
    directory: str,
    parent: str | None,
    *,
    sft: bool,
) -> dict[str, Any]:
    events = records.lines(f"{directory}/metrics.jsonl")
    start = next(
        (row for row in events if row.get("event") in ("run_start", "sft_start")), {}
    )
    end = next(
        (row for row in reversed(events) if row.get("event") in ("run_end", "sft_end")),
        {},
    )
    metadata = records.json(f"{directory}/metadata.json", optional=sft)
    run = records.json(f"{directory}/run.json", optional=not sft)
    summary = records.json(f"{directory}/summary.json", optional=not sft)
    state = {
        **records.object(run.get("sft", {}), f"{directory}:sft"),
        **start,
        **end,
        **summary,
    }
    config = records.object(
        run.get("config", start.get("effective_config", {})), f"{directory}:config"
    )
    model = records.object(config.get("model", {}), f"{directory}:model")
    settings = records.object(config.get("training", {}), f"{directory}:training")
    actual_parent = None
    if sft and (state or run):
        recorded_base = state.get("base_checkpoint")
        known = {
            "pretrain": PRETRAIN,
            **{
                key: f"artifacts/sft-short-qa/{folder}"
                for key, _, folder, _, _ in SFT_RUNS
            },
        }
        if isinstance(recorded_base, str):
            for parent_id, parent_dir in known.items():
                if any(
                    recorded_base == path or recorded_base.endswith("/" + path)
                    for path in (
                        f"{parent_dir}/checkpoints/best.pt",
                        f"{parent_dir}/checkpoints/latest.pt",
                    )
                ):
                    actual_parent = parent_id
                    break
        if actual_parent != parent:
            records.warn(f"SFT 来源记录无法确认预期父模型 {parent}：{directory}")
    weighting = "example" if state.get("loss_weighting") == "example" else "token"
    loss_key = "example_loss" if weighting == "example" else "loss"
    training = [
        {
            "step": int(row["step"]),
            "loss": row["loss"],
            "learningRate": _number(row.get("learning_rate")),
            "gradientNorm": _number(row.get("gradient_norm")),
        }
        for row in events
        if row.get("event") in ("train", "sft_train")
        and _number(row.get("step")) is not None
        and _number(row.get("loss")) is not None
    ]
    validations = []
    for row in events:
        if row.get("event") not in ("validation", "sft_validation"):
            continue
        selected_loss = _number(row.get(loss_key))
        if selected_loss is None or _number(row.get("step")) is None:
            records.warn(f"验证行缺少 {loss_key}，未混用其他口径：{directory}")
            continue
        validations.append(
            {
                "step": int(row["step"]),
                "loss": selected_loss,
                "tokenLoss": _number(row.get("loss")),
                "exampleLoss": _number(row.get("example_loss")),
                "isBest": False,
            }
        )
    best_step = _number(state.get("best_step", metadata.get("bestStep")))
    if best_step is None and validations:
        best_step = min(validations, key=lambda row: row["loss"])["step"]
    for row in validations:
        row["isBest"] = row["step"] == best_step
    step = int(_number(state.get("step", metadata.get("step"))) or 0)
    if training:
        step = max(step, training[-1]["step"])
    status = "missing"
    if end or summary or metadata.get("status") == "completed":
        status = "complete"
    elif metadata.get("status") == "failed":
        status = "failed"
    elif start or metadata.get("status") in ("preparing", "running", "stopping"):
        status = "running"
    parameters = start.get("parameters", {})
    if isinstance(parameters, dict):
        parameters = parameters.get("total")
    initial_train = _number(
        records.object(
            state.get("initial_train", {}), f"{directory}:initial_train"
        ).get(loss_key)
    )
    final_train = _number(
        records.object(state.get("final_train", {}), f"{directory}:final_train").get(
            loss_key
        )
    )
    initial_val = _number(
        records.object(
            state.get("initial_validation", {}), f"{directory}:initial_validation"
        ).get(loss_key)
    )
    final_val = _number(
        records.object(
            state.get("final_validation", {}), f"{directory}:final_validation"
        ).get(loss_key)
    )
    return {
        "id": run_id,
        "title": title,
        "kind": "sft" if sft else "pretrain",
        "parentId": actual_parent,
        "status": status,
        "step": step,
        "maxSteps": int(
            _number(settings.get("max_steps", metadata.get("maxSteps"))) or 0
        ),
        "bestStep": best_step,
        "batchSize": _number(settings.get("batch_size")),
        "parameters": _number(parameters) or _number(metadata.get("parameters")),
        "contextLength": _number(model.get("context_length")),
        "vocabSize": _number(model.get("vocab_size")),
        "device": state.get("device", metadata.get("device")),
        "learningRate": _number(settings.get("learning_rate")),
        "weighting": weighting,
        "initialTrainLoss": initial_train
        if sft
        else (training[0]["loss"] if training else None),
        "finalTrainLoss": final_train
        if sft
        else (training[-1]["loss"] if training else None),
        "initialValidationLoss": initial_val
        if sft
        else (validations[0]["loss"] if validations else None),
        "bestValidationLoss": _number(state.get("best_validation_loss")),
        "finalValidationLoss": final_val
        if sft
        else (validations[-1]["loss"] if validations else None),
        "checkpoints": [
            {
                "kind": kind,
                "path": f"{directory}/checkpoints/{kind}.pt",
                "step": best_step if kind == "best" else (step or None),
                "available": (
                    records.root / directory / "checkpoints" / f"{kind}.pt"
                ).is_file(),
            }
            for kind in ("best", "latest")
        ],
        "training": training,
        "validation": validations,
        "note": (
            "仅监督助手回答和 EOS；按样本平均 loss 选模。"
            if weighting == "example"
            else "仅监督助手回答和 EOS；按 token 平均 loss 选模。"
        )
        if sft
        else "字符级下一词元预测；验证集为语料尾部 10%。",
        "sourcePath": f"{directory}/metrics.jsonl",
    }


def _dataset(
    records: _Records,
    *,
    dataset_id: str,
    name: str,
    purpose: str,
    relative: str,
    used_by: list[str],
    vocabulary: set[str] | None,
    test_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = records.lines(relative)
    examples = []
    categories: Counter[str] = Counter()
    unknown = 0 if vocabulary is not None else None
    max_length = None
    for row in rows:
        if (
            isinstance(row.get("messages"), list)
            and len(row["messages"]) == 2
            and all(isinstance(message, dict) for message in row["messages"])
        ):
            question = row["messages"][0].get("content")
            answer = row["messages"][1].get("content")
        else:
            question = row.get("question")
            answer = row.get("reference_answer", row.get("answer"))
        if not isinstance(question, str) or not isinstance(answer, str):
            records.warn(f"忽略结构不完整的问答：{relative}")
            continue
        sample_id = str(row.get("id", ""))
        category = row.get("category") or (
            sample_id.split("-")[1] if "-" in sample_id else "未分类"
        )
        categories[str(category)] += 1
        formatted = f"問：{question}\n答：{answer}"
        max_length = max(max_length or 0, len(formatted))
        if vocabulary is not None:
            unknown += sum(char not in vocabulary for char in formatted)
        if purpose != "test" and len(examples) < 6:
            examples.append({"id": sample_id, "input": question, "output": answer})
    if test_manifest and test_manifest.get("max_complete_example_tokens") is not None:
        # The frozen manifest explicitly includes BOS/EOS; retain that definition.
        max_length = _number(test_manifest["max_complete_example_tokens"])
    return {
        "id": dataset_id,
        "name": name,
        "purpose": purpose,
        "count": sum(categories.values()),
        "countUnit": "conversations",
        "unknownTokens": unknown,
        "maxLength": max_length,
        "fingerprint": _digest(records.root / relative),
        "sourcePath": relative,
        "examples": examples,
        "categories": [
            {"name": key, "count": value} for key, value in sorted(categories.items())
        ],
        "note": (
            "只用于最终新题检验；不参与训练、调参或检查点选择。"
            "最长长度按冻结清单含 BOS/EOS。"
            if purpose == "test"
            else "用于开发验证与检查点选择，不能当作独立新题。"
            if purpose == "development"
            else "单轮模板：問：{问题}\\n答：{回答}；仅监督回答和 EOS。"
        )
        + ("" if purpose == "test" else " 最长长度为移位输入 token 数（字符级）。"),
        "usedBy": used_by,
    }


def _iso(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result if result.tzinfo is not None else None
    except ValueError:
        return None


def _evaluation(records: _Records) -> dict[str, Any] | None:
    report = records.json("docs/experiments/short-qa-optimization-results.json")
    selected = records.json("artifacts/sft-short-qa/final-selection.json")
    if not report:
        return None
    summary = records.object(report.get("summary", {}), "evaluation:summary")
    previous = records.object(summary.get("previous", {}), "evaluation:previous")
    optimized = records.object(summary.get("optimized", {}), "evaluation:optimized")
    if (
        not previous
        or not optimized
        or not isinstance(report.get("results", []), list)
        or any(not isinstance(row, dict) for row in report.get("results", []))
    ):
        records.warn("独立评测报告结构不完整，暂不展示评分。")
        return None
    audit = records.object(report.get("independence_audit", {}), "evaluation:audit")
    categories = records.object(report.get("categories", {}), "evaluation:categories")
    clean_categories = {}
    for key, value in categories.items():
        category = records.object(value, f"evaluation:category:{key}")
        clean_categories[key] = {
            name: records.object(category.get(name, {}), f"evaluation:{key}:{name}")
            for name in ("previous", "optimized")
        }
    for row in report.get("results", []):
        models = records.object(row.get("models", {}), "evaluation:row:models")
        row["models"] = {
            name: records.object(models.get(name, {}), f"evaluation:row:{name}")
            for name in ("previous", "optimized")
        }
    dates = [
        _iso(value)
        for value in (
            report.get("frozen_at"),
            selected.get("selected_at"),
            report.get("evaluated_at"),
        )
    ]
    before = (
        None
        if any(value is None for value in dates)
        else (
            dates[0] <= dates[1] < dates[2]
            and selected.get("test_outputs_seen_before_selection") is False
            and audit.get("test_used_for_training_or_selection") is False
        )
    )
    if before is not True:
        records.warn(
            "独立测试的冻结/选模/评测时间或用途记录不完整，不能确认先选模后测试。"
        )
    return {
        "total": previous.get("examples", len(report.get("results", []))),
        "previousRunId": "sft-initial",
        "optimizedRunId": "sft-instructions",
        "previousMatches": previous.get("scoring_rule_reference_matches", 0),
        "optimizedMatches": optimized.get("scoring_rule_reference_matches", 0),
        "previousStops": previous.get("eos_stops", 0),
        "optimizedStops": optimized.get("eos_stops", 0),
        "frozenAt": report.get("frozen_at"),
        "selectedAt": selected.get("selected_at"),
        "evaluatedAt": report.get("evaluated_at"),
        "selectionBeforeTest": before,
        "overlap": audit.get("normalized_exact_question_overlap"),
        "testSha256": report.get("test_sha256"),
        "manifestSha256": report.get("manifest_sha256"),
        "selectionMetric": selected.get("selection_metric", "未记录"),
        "categories": [
            {
                "id": key,
                "name": CATEGORY_NAMES.get(key, key),
                "total": value.get("previous", {}).get("examples", 0),
                "previousMatches": value.get("previous", {}).get(
                    "scoring_rule_reference_matches", 0
                ),
                "optimizedMatches": value.get("optimized", {}).get(
                    "scoring_rule_reference_matches", 0
                ),
            }
            for key, value in clean_categories.items()
        ],
        "rows": [
            {
                "id": row.get("id", ""),
                "category": row.get("category", ""),
                "question": row.get("question", ""),
                "reference": row.get("reference_answer", row.get("reference", "")),
                **{
                    name: {
                        "answer": row.get("models", {}).get(name, {}).get("answer", ""),
                        "matched": row.get("models", {})
                        .get(name, {})
                        .get("scoring_rule_reference_match", False),
                        "stopped": row.get("models", {})
                        .get(name, {})
                        .get("eos_stopped", False),
                    }
                    for name in ("previous", "optimized")
                },
            }
            for row in report.get("results", [])
        ],
        "notes": [
            "分数是冻结参考答案匹配，不能等同通用对话准确率。",
            "未命中可能包含措辞合理的回答；未使用语义裁判。",
            "独立性审计覆盖所有 SFT 训练和选模验证文件，零标准化相同问题；"
            "未证明模板或意图完全独立。",
            "最终测试只用于报告；后续训练须根据开发集诊断，并另建独立测试集。",
        ],
    }


def _stages(
    datasets: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    evaluation: dict[str, Any] | None,
    source: dict[str, Any],
    cache: dict[str, Any],
    vocabulary_policy: str,
) -> list[dict[str, Any]]:
    data = {row["id"]: row for row in datasets}
    pretrain, *sft = runs
    corpus = data["corpus"]
    complete_sft = all(row["status"] == "complete" for row in sft)

    def fact(label: str, value: Any) -> dict[str, str]:
        return {"label": label, "value": "未记录" if value is None else str(value)}

    stages = [
        (
            "corpus",
            "原始语料",
            "查看来源、清洗与原文规模，保留繁体和异体字。",
            "complete" if corpus["count"] else "missing",
            [
                fact("来源", source.get("source")),
                fact("字符", corpus["count"]),
                fact("清洗", source.get("cleaning")),
            ],
            [],
            ["corpus"],
        ),
        (
            "tokenize",
            "分词与数据划分",
            vocabulary_policy + "；原文尾部 10% 用于基础验证。",
            "complete"
            if cache.get("splits", {}).get("train", {}).get("tokens") is not None
            and cache.get("splits", {}).get("validation", {}).get("tokens") is not None
            and pretrain["vocabSize"]
            else "missing",
            [
                fact("词表", pretrain["vocabSize"]),
                fact("上下文", pretrain["contextLength"]),
                fact(
                    "训练 token（含 EOS）",
                    cache.get("splits", {}).get("train", {}).get("tokens"),
                ),
                fact(
                    "验证 token（含 EOS）",
                    cache.get("splits", {}).get("validation", {}).get("tokens"),
                ),
            ],
            ["corpus"],
            ["pretrain-train", "pretrain-validation"],
        ),
        (
            "pretrain",
            "基础预训练",
            "从小说学习下一字符预测，保存基础权重。",
            pretrain["status"],
            [
                fact("参数", pretrain["parameters"]),
                fact("步数", pretrain["step"]),
                fact("最佳验证 loss", pretrain["bestValidationLoss"]),
            ],
            ["pretrain-train", "pretrain-validation"],
            ["pretrain"],
        ),
        (
            "sft",
            "对话数据与监督微调",
            "初版、对照问答、自然指令三轮；仅监督助手回答和 EOS。",
            "complete"
            if complete_sft
            else "running"
            if any(row["status"] == "running" for row in sft)
            else "missing",
            [fact(row["title"] + "步数", row["step"]) for row in sft],
            [
                "pretrain",
                "sft-initial-train",
                "sft-balanced-train",
                "sft-instructions-train",
            ],
            [row["id"] for row in sft],
        ),
        (
            "validation",
            "开发验证",
            "用开发集诊断错误和调参；与最终新题测试分开。",
            "complete" if complete_sft else "missing",
            [
                fact("初版验证问答", data["sft-initial-dev"]["count"]),
                fact("优化开发问答", data["sft-instructions-dev"]["count"]),
                fact("损失口径", "初版按 token；后两轮按样本，不可直接混为同一曲线"),
            ],
            ["sft-initial-dev", "sft-balanced-dev", "sft-instructions-dev"],
            [row["id"] for row in sft],
        ),
        (
            "selection",
            "检查点选择",
            "依据开发验证损失选最佳权重；训练最后一步未必最好。",
            "complete"
            if complete_sft and evaluation and evaluation["selectionBeforeTest"]
            else "missing",
            [fact(row["title"] + "最佳步", row["bestStep"]) for row in sft],
            [row["id"] for row in sft],
            ["sft-instructions"],
        ),
        (
            "evaluation",
            "独立新题测试",
            "先冻结问题和参考答案、选定检查点，再进行 120 道单轮测试。",
            "complete" if evaluation else "missing",
            [
                fact(
                    "冻结参考匹配",
                    f"{evaluation['previousMatches']}/{evaluation['total']} → "
                    f"{evaluation['optimizedMatches']}/{evaluation['total']}"
                    if evaluation
                    else None,
                ),
                fact(
                    "先选模后测试",
                    evaluation["selectionBeforeTest"] if evaluation else None,
                ),
            ],
            ["frozen-test", "sft-initial", "sft-instructions"],
            ["independent-evaluation"],
        ),
        (
            "iteration",
            "错误分析与下一轮迭代",
            "逐题查看遗漏、无关回答和基础错误；下一轮依据开发集优化并另建新题。",
            "complete" if evaluation else "missing",
            [
                fact("评分边界", "参考匹配不等于语义正确率"),
                fact("后续测试", "冻结新测试；当前 120 题不再作为新的独立测试"),
            ],
            ["independent-evaluation"],
            [],
        ),
    ]
    return [
        {
            "id": item[0],
            "order": index,
            "title": item[1],
            "description": item[2],
            "status": item[3],
            "facts": item[4],
            "inputs": item[5],
            "outputs": item[6],
        }
        for index, item in enumerate(stages, 1)
    ]


def collect_lifecycle(
    project_root: Path | str, *, source: str = "local-artifacts"
) -> dict[str, Any]:
    """Collect the full recorded experiment without mutating training artifacts."""
    if source not in {"local-artifacts", "recorded-snapshot"}:
        raise ValueError("Unsupported lifecycle source")
    records = _Records(Path(project_root).resolve())
    pretrain = _run(
        records, "pretrain", "《红楼梦》基础模型", PRETRAIN, None, sft=False
    )
    runs = [pretrain] + [
        _run(
            records,
            run_id,
            title,
            f"artifacts/sft-short-qa/{directory}",
            parent,
            sft=True,
        )
        for run_id, title, directory, parent, _ in SFT_RUNS
    ]
    tokenizer = records.json(f"{PRETRAIN}/tokenizer.json")
    request = records.json(f"{PRETRAIN}/request.json", optional=True)
    reference = request.get("tokenizerCorpusText")
    vocabulary_policy = (
        "字符词表使用共享训练参考的前 90%，不含验证后缀"
        if isinstance(reference, str)
        else "字符级词表，来源见 tokenizer.json"
    )
    vocabulary = (
        set(tokenizer["tokens"])
        if isinstance(tokenizer.get("tokens"), list)
        and all(isinstance(token, str) for token in tokenizer["tokens"])
        else None
    )
    corpus = records.text(f"{PRETRAIN}/corpus.txt")
    source_manifest = records.json("artifacts/corpora/hongloumeng.source.json")
    cache = {}
    manifests = sorted((records.root / PRETRAIN / "cache").glob("*/manifest.json"))
    if manifests:
        cache = records.json(manifests[0].relative_to(records.root).as_posix())
    else:
        records.warn(f"分词缓存清单缺失：{PRETRAIN}/cache/*/manifest.json")
    cache["data_config"] = records.object(
        cache.get("data_config", {}), "cache:data_config"
    )
    cache["splits"] = records.object(cache.get("splits", {}), "cache:splits")
    for split_name in ("train", "validation"):
        cache["splits"][split_name] = records.object(
            cache["splits"].get(split_name, {}), f"cache:{split_name}"
        )
    split_fraction = _number(cache["data_config"].get("validation_fraction", 0.1))
    if split_fraction is None or not 0 < split_fraction < 1:
        records.warn("缓存切分比例无效；数据展示暂使用默认 90%/10%。")
        split_fraction = 0.1
    split = int(len(corpus) * (1 - split_fraction)) if corpus is not None else 0
    datasets = []
    for dataset_id, name, text, purpose in (
        ("corpus", "《红楼梦》清洗后全文", corpus, "pretraining"),
        (
            "pretrain-train",
            "小说训练部分（前 90%）",
            corpus[:split] if corpus is not None else None,
            "pretraining",
        ),
        (
            "pretrain-validation",
            "小说验证部分（尾部 10%）",
            corpus[split:] if corpus is not None else None,
            "development",
        ),
    ):
        datasets.append(
            {
                "id": dataset_id,
                "name": name,
                "purpose": purpose,
                "count": len(text) if text is not None else 0,
                "countUnit": "characters",
                "unknownTokens": sum(char not in vocabulary for char in text)
                if text is not None and vocabulary is not None
                else None,
                "maxLength": None,
                "fingerprint": hashlib.sha256(text.encode("utf-8")).hexdigest()
                if text is not None
                else None,
                "sourcePath": f"{PRETRAIN}/corpus.txt",
                "examples": [
                    {"id": dataset_id + "-excerpt", "input": text[:180], "output": None}
                ]
                if text
                else [],
                "categories": [],
                "note": "同一原文按字符顺序切分；token 缓存每个部分另加 EOS。",
                "usedBy": ["pretrain"],
            }
        )
    if isinstance(reference, str):
        fitted_reference = reference[: int(len(reference) * 0.9)]
        datasets.append(
            {
                "id": "tokenizer-reference",
                "name": "共享词表训练参考",
                "purpose": "pretraining",
                "count": len(fitted_reference),
                "countUnit": "characters",
                "unknownTokens": sum(
                    char not in vocabulary for char in fitted_reference
                )
                if vocabulary is not None
                else None,
                "maxLength": None,
                "fingerprint": hashlib.sha256(
                    fitted_reference.encode("utf-8")
                ).hexdigest(),
                "sourcePath": f"{PRETRAIN}/request.json",
                "examples": [
                    {
                        "id": "tokenizer-reference-excerpt",
                        "input": fitted_reference[:180],
                        "output": None,
                    }
                ],
                "categories": [],
                "note": "来自对照语料各自的训练前缀；分词器再取共享参考前 90%。"
                "实际小说训练部分仍有少量 UNK。",
                "usedBy": ["pretrain"],
            }
        )
    for run_id, title, _, _, data_dir in SFT_RUNS:
        for split_name, filename, purpose in (
            ("train", "train", "sft"),
            ("dev", "validation", "development"),
        ):
            datasets.append(
                _dataset(
                    records,
                    dataset_id=f"{run_id}-{split_name}",
                    name=f"{title} · {'训练' if split_name == 'train' else '开发验证'}",
                    purpose=purpose,
                    relative=f"data/{data_dir}/{filename}.jsonl",
                    used_by=[run_id],
                    vocabulary=vocabulary,
                )
            )
    test_manifest = records.json("data/short-qa-v2/test-manifest.json")
    datasets.append(
        _dataset(
            records,
            dataset_id="frozen-test",
            name="冻结独立新题（120 题）",
            purpose="test",
            relative="data/short-qa-v2/test.jsonl",
            used_by=["independent-evaluation"],
            vocabulary=vocabulary,
            test_manifest=test_manifest,
        )
    )
    evaluation = _evaluation(records)
    return {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "stages": _stages(
            datasets, runs, evaluation, source_manifest, cache, vocabulary_policy
        ),
        "datasets": datasets,
        "runs": runs,
        "evaluation": evaluation,
        "warnings": records.warnings,
        "chatModels": [
            {
                "id": model_id,
                "label": title,
                "available": (records.root / checkpoint).is_file(),
            }
            for model_id, (checkpoint, title) in CHAT_REGISTRY.items()
        ],
    }


def chat_from_registry(project_root: Path | str, payload: Any) -> dict[str, Any]:
    """Run one CPU answer from a fixed registry; never accept filesystem paths."""
    if not isinstance(payload, dict) or set(payload) - {
        "modelId",
        "prompt",
        "maxNewTokens",
    }:
        raise LifecycleError(400, "对话请求只接受 modelId、prompt、maxNewTokens。")
    model_id, prompt = payload.get("modelId"), payload.get("prompt")
    if not isinstance(model_id, str) or model_id not in CHAT_REGISTRY:
        raise LifecycleError(400, "请选择已登记的三个微调模型之一。")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 56:
        raise LifecycleError(400, "问题必须是 1 到 56 个字符的非空文本。")
    if re.search(r"(?:^|\n)[問答]：", prompt):
        raise LifecycleError(400, "问题不能包含保留的对话角色边界。")
    limit = payload.get("maxNewTokens", 32)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 48:
        raise LifecycleError(400, "maxNewTokens 必须是 1 到 48 之间的整数。")
    root = Path(project_root).resolve()
    checkpoint = root / CHAT_REGISTRY[model_id][0]
    if not checkpoint.is_file():
        raise LifecycleError(404, "本机缺少所选模型的检查点；仍可查看完整记录。")
    records = _Records(root)
    tokenizer = records.json(
        f"{checkpoint.parent.parent.relative_to(root)}/tokenizer.json"
    )
    tokens = tokenizer.get("tokens")
    if not isinstance(tokens, list) or not all(
        isinstance(token, str) for token in tokens
    ):
        raise LifecycleError(503, "模型词表记录缺失。")
    unknown = sorted(set(prompt) - set(tokens))
    if unknown:
        raise LifecycleError(400, f"当前字符词表不包含：{''.join(unknown[:12])}")
    if not _CHAT_SLOT.acquire(blocking=False):
        raise LifecycleError(409, "已有一个对话正在生成，请稍后再试。")
    try:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "src")
        environment["OMP_NUM_THREADS"] = "1"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "tinyllm.sft_evaluate",
                "chat",
                "--json",
                "--checkpoint",
                str(checkpoint),
                "--prompt",
                prompt,
                "--device",
                "cpu",
                "--max-new-tokens",
                str(limit),
            ],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=CHAT_TIMEOUT,
            check=False,
        )
        if result.returncode:
            raise LifecycleError(
                422, "当前模型无法生成此问题，请检查词表与上下文长度。"
            )
        try:
            answer = json.loads(result.stdout)
            if not isinstance(answer, dict) or not isinstance(
                answer.get("answer"), str
            ):
                raise ValueError("invalid generation output")
        except ValueError as exc:
            raise LifecycleError(502, "模型进程未返回有效的对话结果。") from exc
        summary = records.json(
            f"{checkpoint.parent.parent.relative_to(root)}/summary.json"
        )
        return {
            "modelId": model_id,
            "question": prompt,
            "answer": answer["answer"],
            "rawAnswer": answer.get("raw_answer", answer["answer"]),
            "stopped": bool(answer.get("eos_stopped")),
            "step": summary.get("best_step", 0),
            "generatedTokens": answer.get("generated_tokens", 0),
        }
    except subprocess.TimeoutExpired as exc:
        raise LifecycleError(504, "本机生成超时，请稍后重试。") from exc
    finally:
        _CHAT_SLOT.release()
