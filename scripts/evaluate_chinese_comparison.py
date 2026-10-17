"""Evaluate matched dashboard runs on the large run's actual unseen tail split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import torch

from tinyllm.checkpoint import (
    load_checkpoint,
    resume_signature,
    tokenizer_fingerprint,
    validate_checkpoint_data,
    validate_checkpoint_tokenizer,
)
from tinyllm.config import ExperimentConfig
from tinyllm.data import TokenBatcher, load_train_validation_documents
from tinyllm.data_cache import build_data_identity
from tinyllm.generate import generate_tokens
from tinyllm.model import build_model, parameter_report
from tinyllm.runtime import safe_perplexity, select_device, synchronize
from tinyllm.tokenizer import Tokenizer, tokenizer_from_dict
from tinyllm.train import evaluate_model

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = re.compile(r"run-[a-f0-9]{12}\Z")
CONTEXT_LENGTH = 64
DEFAULT_PROMPTS = ("清晨，", "寶玉道：“", "他想了想，")


@dataclass(frozen=True)
class RecordedRun:
    run_id: str
    request: dict[str, Any]
    checkpoint: dict[str, Any]
    checkpoint_sha256: str
    config: ExperimentConfig
    tokenizer: Tokenizer
    corpus: str
    validation_text: str


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def longest_training_match(new_text: str, train_text: str) -> int:
    return (
        SequenceMatcher(None, new_text, train_text, autojunk=False)
        .find_longest_match()
        .size
    )


def positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def load_run(run_id: str, runs_root: Path, snapshot_dir: Path) -> RecordedRun:
    directory = runs_root / run_id
    request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    if not isinstance(request, dict) or not isinstance(request.get("corpusText"), str):
        raise ValueError(f"{run_id}: request.json must contain corpusText")
    # Pin one atomic checkpoint inode, so its SHA, step and weights refer to
    # exactly the same version even if a final save replaces latest.pt.
    snapshot = snapshot_dir / f"{run_id}.pt"
    with (
        (directory / "checkpoints" / "latest.pt").open("rb") as source,
        snapshot.open("wb") as target,
    ):
        shutil.copyfileobj(source, target)
    checkpoint = load_checkpoint(snapshot, map_location="cpu")
    config = ExperimentConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    validate_checkpoint_tokenizer(checkpoint, tokenizer)
    if config.model.type != "gpt" or config.model.context_length != CONTEXT_LENGTH:
        raise ValueError(
            f"{run_id}: this comparison requires TinyGPT context_length=64"
        )
    if (
        len(config.data.train_files) != 1
        or config.data.validation_files
        or config.data.validation_fraction != 0.1
    ):
        raise ValueError(f"{run_id}: expected one corpus with its own 90%/10% split")
    identity = build_data_identity(config.data, tokenizer)
    validate_checkpoint_data(checkpoint, identity.fingerprint)
    train_documents, validation_documents = load_train_validation_documents(config.data)
    validate_checkpoint_data(
        checkpoint, build_data_identity(config.data, tokenizer).fingerprint
    )
    corpus = request["corpusText"].replace("\r\n", "\n").replace("\r", "\n")
    split = int(len(corpus) * 0.9)
    if train_documents != [corpus[:split]] or validation_documents != [corpus[split:]]:
        raise ValueError(
            f"{run_id}: request corpus does not match checkpoint data split"
        )
    if checkpoint.get("resume_signature") != resume_signature(config.to_dict()):
        raise ValueError(f"{run_id}: checkpoint training signature is inconsistent")
    if int(checkpoint["step"]) != config.training.max_steps:
        raise ValueError(
            f"{run_id}: latest checkpoint has not completed its step budget"
        )
    expected_tokens = (
        config.training.max_steps * config.training.batch_size * CONTEXT_LENGTH
    )
    if int(checkpoint["tokens_seen"]) != expected_tokens:
        raise ValueError(f"{run_id}: tokens_seen does not match the configured budget")
    return RecordedRun(
        run_id=run_id,
        request=request,
        checkpoint=checkpoint,
        checkpoint_sha256=sha256_file(snapshot),
        config=config,
        tokenizer=tokenizer,
        corpus=corpus,
        validation_text=validation_documents[0],
    )


def validate_matched_runs(small: RecordedRun, large: RecordedRun) -> None:
    if tokenizer_fingerprint(small.tokenizer) != tokenizer_fingerprint(large.tokenizer):
        raise ValueError("Runs do not share the same tokenizer fingerprint")
    if asdict(small.config.model) != asdict(large.config.model):
        raise ValueError("Runs do not share the same model configuration")
    if small.config.seed != large.config.seed:
        raise ValueError("Runs do not share the same training seed")
    if small.checkpoint["resume_signature"] != large.checkpoint["resume_signature"]:
        raise ValueError(
            "Runs differ in optimizer, schedule, device or training budget"
        )
    for field in ("step", "tokens_seen"):
        if small.checkpoint[field] != large.checkpoint[field]:
            raise ValueError(f"Runs do not share the same completed {field} budget")
    if (
        small.config.data.add_eos_between_documents
        != large.config.data.add_eos_between_documents
    ):
        raise ValueError("Runs use different document EOS policies")


def evaluation_dataset(
    owner: RecordedRun, label: str, *, max_batches: int | None
) -> tuple[TokenBatcher, dict[str, Any]]:
    tokens = owner.tokenizer.encode(
        owner.validation_text, add_eos=owner.config.data.add_eos_between_documents
    )
    batcher = TokenBatcher(tokens, CONTEXT_LENGTH, seed=owner.config.seed + 1)
    windows = (len(tokens) - 1) // CONTEXT_LENGTH
    batch_size = owner.config.training.batch_size
    total_batches = math.ceil(windows / batch_size)
    evaluated_batches = (
        min(max_batches, total_batches) if max_batches else total_batches
    )
    evaluated_windows = min(windows, evaluated_batches * batch_size)
    target_count = evaluated_windows * CONTEXT_LENGTH
    unk_id = owner.tokenizer.unk_id
    unknown = tokens.count(unk_id) if unk_id is not None else 0
    unknown_targets = (
        tokens[1 : target_count + 1].count(unk_id) if unk_id is not None else 0
    )
    start = len(owner.corpus) - len(owner.validation_text)
    metadata = {
        "id": label,
        "source_run_id": owner.run_id,
        "source": owner.request.get("corpusSource") or owner.request.get("name"),
        "source_corpus_sha256": sha256_text(owner.corpus),
        "source_data_fingerprint": owner.checkpoint["data_fingerprint"],
        "split": "actual training corpus ordered final 10%; not tokenizer reference",
        "character_range": [start, len(owner.corpus)],
        "characters": len(owner.validation_text),
        "text_sha256": sha256_text(owner.validation_text),
        "token_count": len(tokens),
        "unknown_token_count": unknown,
        "unknown_token_rate": unknown / len(tokens),
        "evaluated_unknown_target_count": unknown_targets,
        "evaluated_unknown_target_rate": unknown_targets / target_count,
        "context_length": CONTEXT_LENGTH,
        "batch_size": batch_size,
        "total_complete_windows": windows,
        "evaluated_windows": evaluated_windows,
        "total_batches": total_batches,
        "evaluated_batches": evaluated_batches,
        "total_complete_target_count": windows * CONTEXT_LENGTH,
        "evaluated_target_count": target_count,
        "trailing_target_count_not_evaluated": len(tokens)
        - 1
        - windows * CONTEXT_LENGTH,
        "complete_window_coverage": evaluated_windows / windows,
        "evaluation_scope": "full" if evaluated_windows == windows else "first_batches",
        "raw_data_identity_verified": True,
    }
    return batcher, metadata


def compare(args: argparse.Namespace) -> dict[str, Any]:
    device = select_device(args.device)
    with tempfile.TemporaryDirectory(prefix="tinyllm-chinese-comparison-") as temporary:
        small = load_run(args.small_run_id, args.runs_root, Path(temporary))
        large = load_run(args.large_run_id, args.runs_root, Path(temporary))
        validate_matched_runs(small, large)
        owners = [(large, "large_holdout")]
        if not args.skip_small_validation:
            owners.append((small, "small_holdout"))
        prepared = [
            evaluation_dataset(owner, label, max_batches=args.max_eval_batches)
            for owner, label in owners
        ]
        prompts = args.prompt or list(DEFAULT_PROMPTS)
        report: dict[str, Any] = {
            "schema_version": 1,
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "device": str(device),
            "torch_version": str(torch.__version__),
            "comparison": (
                "same model, tokenizer, seed and token budget; "
                "different training corpora"
            ),
            "tokenizer_sha256": tokenizer_fingerprint(small.tokenizer),
            "tokenizer_vocab_size": small.tokenizer.vocab_size,
            "model_config": asdict(small.config.model),
            "training_seed": small.config.seed,
            "training_signature": small.checkpoint["resume_signature"],
            "datasets": [metadata for _, metadata in prepared],
            "generation_settings": {
                "prompts": prompts,
                "seed": args.generation_seed,
                "max_new_tokens": args.generation_tokens,
                "temperature": 0.8,
                "top_k": min(20, small.tokenizer.vocab_size),
                "top_p": 0.95,
            },
            "runs": [],
        }
        for role, run in (("small", small), ("large", large)):
            print(
                f"Evaluating {role}: {run.run_id} on {device}",
                file=sys.stderr,
                flush=True,
            )
            model = build_model(run.config.model).to(device)
            model.load_state_dict(run.checkpoint["model_state"], strict=True)
            parameters = parameter_report(model)["total"]
            run_report: dict[str, Any] = {
                "role": role,
                "run_id": run.run_id,
                "name": run.request.get("name"),
                "corpus_source": run.request.get("corpusSource"),
                "corpus_sha256": sha256_text(run.corpus),
                "training_data_fingerprint": run.checkpoint["data_fingerprint"],
                "checkpoint": "latest",
                "checkpoint_sha256": run.checkpoint_sha256,
                "parameters": parameters,
                "step": run.checkpoint["step"],
                "max_steps": run.config.training.max_steps,
                "tokens_seen": run.checkpoint["tokens_seen"],
                "batch_size": run.config.training.batch_size,
                "training_characters": int(len(run.corpus) * 0.9),
                "validation": {},
                "generations": [],
            }
            for batcher, metadata in prepared:
                synchronize(device)
                started = time.perf_counter()
                loss = evaluate_model(
                    model,
                    batcher,
                    batch_size=metadata["batch_size"],
                    max_batches=metadata["evaluated_batches"],
                    device=device,
                )
                synchronize(device)
                run_report["validation"][metadata["id"]] = {
                    "loss": loss,
                    "perplexity": safe_perplexity(loss),
                    "evaluated_target_count": metadata["evaluated_target_count"],
                    "evaluated_batches": metadata["evaluated_batches"],
                    "elapsed_seconds": time.perf_counter() - started,
                }
            for prompt in prompts:
                generated = generate_tokens(
                    model,
                    run.tokenizer,
                    prompt,
                    context_length=CONTEXT_LENGTH,
                    max_new_tokens=args.generation_tokens,
                    device=device,
                    temperature=0.8,
                    top_k=min(20, run.tokenizer.vocab_size),
                    top_p=0.95,
                    seed=args.generation_seed,
                )
                matched = longest_training_match(
                    generated.new_text, run.corpus[: int(len(run.corpus) * 0.9)]
                )
                run_report["generations"].append(
                    {
                        "prompt": prompt,
                        "prompt_unknown_token_count": run.tokenizer.encode(
                            prompt
                        ).count(run.tokenizer.unk_id),
                        "text": generated.text,
                        "new_text": generated.new_text,
                        "new_token_count": len(generated.new_token_ids),
                        "used_kv_cache": generated.used_kv_cache,
                        "cache_bytes": generated.peak_kv_cache_bytes,
                        "new_text_characters": len(generated.new_text),
                        "longest_training_match_characters": matched,
                        "longest_training_match_ratio": (
                            matched / len(generated.new_text)
                            if generated.new_text
                            else 0.0
                        ),
                    }
                )
            report["runs"].append(run_report)
            del model
        if report["runs"][0]["parameters"] != report["runs"][1]["parameters"]:
            raise ValueError("Loaded models do not have identical parameter counts")
        small_result = report["runs"][0]["validation"]["large_holdout"]
        large_result = report["runs"][1]["validation"]["large_holdout"]
        report["large_holdout_comparison"] = {
            "large_minus_small_loss": large_result["loss"] - small_result["loss"],
            "large_to_small_perplexity_ratio": (
                large_result["perplexity"] / small_result["perplexity"]
            ),
        }
        return report


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# 中文语料扩展对照评估",
        "",
        "两组使用相同模型配置、分词器、训练随机种子和训练 token 预算。",
        (
            "主评估集是大语料实际训练文本末 10%，与该次训练的前 90% 按字符位置分离；"
            "未使用分词器参考语料的末 10%。"
        ),
        "验证采用连续、非重叠的 64-token 窗口，舍弃不足一个完整窗口的尾部目标。",
        "",
        (
            f"设备：`{report['device']}`；词表：{report['tokenizer_vocab_size']:,}；"
            f"训练 seed：{report['training_seed']}。"
        ),
        f"分词器 SHA256：`{report['tokenizer_sha256']}`。",
        "",
        "| 模型 | Run ID | 参数量 | 步数 | 训练 tokens |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        label = "小语料控制" if run["role"] == "small" else "大中文语料"
        lines.append(
            f"| {label} | `{run['run_id']}` | {run['parameters']:,} | "
            f"{run['step']:,} | {run['tokens_seen']:,} |"
        )
    lines += ["", "## 固定评估集", ""]
    for dataset in report["datasets"]:
        lines += [
            f"**{dataset['id']}**：{dataset['source']}。",
            (
                f"字符区间 `{dataset['character_range']}`，共 "
                f"{dataset['characters']:,} 字符；SHA256 `{dataset['text_sha256']}`。"
            ),
            (
                f"实际评估 {dataset['evaluated_batches']:,}/"
                f"{dataset['total_batches']:,} 批、"
                f"{dataset['evaluated_target_count']:,}/"
                f"{dataset['total_complete_target_count']:,} 个目标"
                f"（完整窗口覆盖 {dataset['complete_window_coverage']:.1%}）。"
            ),
            (
                f"未知 token {dataset['unknown_token_count']:,}/"
                f"{dataset['token_count']:,}（{dataset['unknown_token_rate']:.4%}）；"
                f"已评估目标中未知率 {dataset['evaluated_unknown_target_rate']:.4%}。"
            ),
            "",
        ]
        if dataset["evaluation_scope"] != "full":
            lines += [
                "本次显式限制了批次数，结果仅代表上述确定性前缀，不是全量验证。",
                "",
            ]
    lines += [
        "## 真实评估结果",
        "",
        "| 模型 | 同一评估集 | Loss | Perplexity | 目标数 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        label = "小语料控制" if run["role"] == "small" else "大中文语料"
        for dataset, result in run["validation"].items():
            lines.append(
                f"| {label} | {dataset} | {result['loss']:.5f} | "
                f"{result['perplexity']:.3f} | {result['evaluated_target_count']:,} |"
            )
    difference = report["large_holdout_comparison"]
    lines += [
        "",
        (
            f"主评估集 Loss 差值（大语料减小语料）："
            f"**{difference['large_minus_small_loss']:+.5f}**；Perplexity 比值："
            f"**{difference['large_to_small_perplexity_ratio']:.4f}**。"
        ),
        "",
        "## 相同提示的真实续写",
        "",
        (
            "两组均为 temperature=0.8、"
            f"top-k={report['generation_settings']['top_k']}、top-p=0.95、"
            f"seed={report['generation_settings']['seed']}，最多生成 "
            f"{report['generation_settings']['max_new_tokens']} tokens。"
        ),
        "",
    ]
    for index, prompt in enumerate(report["generation_settings"]["prompts"]):
        lines += [f"### 提示：{prompt}", ""]
        for run in report["runs"]:
            label = "小语料控制" if run["role"] == "small" else "大中文语料"
            sample = run["generations"][index]
            text = sample["text"].replace("\n", "\n> ")
            lines += [
                f"**{label}**",
                "",
                f"> {text}",
                "",
                (
                    "续写与对应训练文本的最长连续匹配："
                    f"{sample['longest_training_match_characters']}/"
                    f"{sample['new_text_characters']} 字符"
                    f"（{sample['longest_training_match_ratio']:.1%}）。"
                ),
                "",
            ]
    lines += [
        "## 可复核信息",
        "",
        (
            "JSON 报告保留完整模型配置、原始语料及检查点 SHA256、数据指纹、"
            "目标数、覆盖范围和生成设置。"
        ),
        "主验证集没有进入大语料训练输入；按位置隔离不等于对自然文本中的重复片段做过去重。",
        "小语料验证集用于观察原领域适配，不能与主验证集的 loss 数值直接比较。",
        "最长连续匹配只描述逐字重合长度；匹配较少不构成生成质量更高的证据。",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-run-id", required=True)
    parser.add_argument("--large-run-id", required=True)
    parser.add_argument(
        "--runs-root", type=Path, default=ROOT / "artifacts" / "live-runs"
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    parser.add_argument("--max-eval-batches", type=positive_integer)
    parser.add_argument("--skip-small-validation", action="store_true")
    parser.add_argument("--generation-tokens", type=positive_integer, default=80)
    parser.add_argument("--generation-seed", type=int, default=1337)
    parser.add_argument(
        "--prompt", action="append", help="Exactly three repeatable prompts"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "artifacts" / "chinese-comparison" / "report.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=ROOT / "artifacts" / "chinese-comparison" / "report.md",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not RUN_ID.fullmatch(args.small_run_id) or not RUN_ID.fullmatch(
        args.large_run_id
    ):
        parser.error(
            "run IDs must have the form run- followed by 12 lowercase hex digits"
        )
    if args.small_run_id == args.large_run_id:
        parser.error("small and large run IDs must be different")
    if args.prompt is not None and (len(args.prompt) != 3 or not all(args.prompt)):
        parser.error("supply exactly three nonempty --prompt values")
    if args.generation_seed < 0 or args.generation_seed >= 2**32:
        parser.error("generation seed must be between 0 and 2**32-1")
    if args.output_json.resolve() == args.output_markdown.resolve():
        parser.error("JSON and Markdown output paths must be different")
    try:
        report = compare(args)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        args.output_markdown.write_text(markdown_report(report), encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Comparison failed: {exc}\n")
    print(
        json.dumps(
            {"json": str(args.output_json), "markdown": str(args.output_markdown)}
        )
    )


if __name__ == "__main__":
    main()
