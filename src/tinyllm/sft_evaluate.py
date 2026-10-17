"""Compare short single-turn SFT answers and run the same dialogue template."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from tinyllm.checkpoint import load_checkpoint, validate_checkpoint_tokenizer
from tinyllm.config import ExperimentConfig
from tinyllm.generate import generate_tokens
from tinyllm.model import build_model
from tinyllm.runtime import select_device
from tinyllm.sft_data import (
    TEMPLATE_VERSION,
    EncodedConversation,
    collate_examples,
    encode_conversations,
    read_conversations,
    render_prompt,
)
from tinyllm.tokenizer import Tokenizer, tokenizer_from_dict


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_model(
    checkpoint: dict[str, Any], device: torch.device
) -> tuple[nn.Module, Tokenizer, ExperimentConfig]:
    if checkpoint["format_version"] != 2:
        raise ValueError("Short dialogue evaluation requires a v2 checkpoint")
    config = ExperimentConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    validate_checkpoint_tokenizer(checkpoint, tokenizer)
    if tokenizer.eos_id is None:
        raise ValueError("Short dialogue evaluation requires an EOS token")
    model = build_model(config.model.with_vocab_size(tokenizer.vocab_size)).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, tokenizer, config


def _sft_metadata(checkpoint: dict[str, Any]) -> dict[str, Any]:
    extra = checkpoint.get("extra_state")
    metadata = extra.get("sft") if isinstance(extra, dict) else None
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint has no SFT dialogue template metadata")
    if metadata.get("template_version") != TEMPLATE_VERSION:
        raise ValueError("Checkpoint SFT dialogue template version is incompatible")
    return metadata


@torch.inference_mode()
def evaluate_assistant_loss(
    model: nn.Module,
    examples: list[EncodedConversation],
    *,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Weight teacher-forced assistant/EOS loss by tokens, excluding -100 labels."""

    if batch_size <= 0 or not examples:
        raise ValueError("Loss evaluation requires examples and positive batch_size")
    total_loss = 0.0
    supervised_tokens = 0
    was_training = model.training
    model.eval()
    try:
        for offset in range(0, len(examples), batch_size):
            inputs, labels = collate_examples(
                examples[offset : offset + batch_size], device=device
            )
            logits = model(inputs)
            loss_sum = float(
                F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ).item()
            )
            if not math.isfinite(loss_sum):
                raise RuntimeError("Non-finite assistant evaluation loss")
            total_loss += loss_sum
            supervised_tokens += int(labels.ne(-100).sum().item())
    finally:
        model.train(was_training)
    if supervised_tokens == 0:
        raise ValueError("Loss evaluation has no supervised assistant tokens")
    return {
        "loss": total_loss / supervised_tokens,
        "supervised_tokens": supervised_tokens,
        "examples": len(examples),
    }


def _generate_answer(
    model: nn.Module,
    tokenizer: Tokenizer,
    question: str,
    *,
    context_length: int,
    max_new_tokens: int,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    prompt = render_prompt(question)
    prompt_ids = tokenizer.encode(prompt)
    if tokenizer.unk_id is not None and tokenizer.unk_id in prompt_ids:
        raise ValueError(
            "Dialogue prompt contains unknown tokens; use known characters"
        )
    available_tokens = context_length - len(prompt_ids)
    if available_tokens <= 0:
        raise ValueError("Dialogue prompt leaves no context space for an answer")
    effective_limit = min(max_new_tokens, available_tokens)
    result = generate_tokens(
        model,
        tokenizer,
        prompt,
        context_length=context_length,
        max_new_tokens=effective_limit,
        device=device,
        greedy=True,
        temperature=1.0,
        top_k=None,
        top_p=None,
        seed=seed,
        add_bos=False,
        use_kv_cache=True,
    )
    eos_stopped = bool(
        result.new_token_ids and result.new_token_ids[-1] == tokenizer.eos_id
    )
    answer_ids = result.new_token_ids[:-1] if eos_stopped else result.new_token_ids
    return {
        # Hide only a terminating EOS. UNK/BOS/PAD must remain visible and prevent
        # literal reference matching when the generated sequence contains them.
        "answer": tokenizer.decode(
            answer_ids, skip_special_tokens=False, errors="replace"
        ),
        "raw_answer": tokenizer.decode(
            result.new_token_ids, skip_special_tokens=False, errors="replace"
        ),
        "new_token_ids": result.new_token_ids,
        "generated_tokens": len(result.new_token_ids),
        "generated_unknown_tokens": (
            result.new_token_ids.count(tokenizer.unk_id)
            if tokenizer.unk_id is not None
            else 0
        ),
        "eos_stopped": eos_stopped,
        "stop_reason": "eos" if eos_stopped else "max_new_tokens",
        "prompt_tokens": len(prompt_ids),
        "max_new_tokens": effective_limit,
        "context_budget_limited": effective_limit < max_new_tokens,
        "prompt_truncated": False,
    }


def _generation_summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    count = len(rows)
    return {
        "examples": count,
        "reference_exact_matches": sum(row[name]["exact_match"] for row in rows),
        "reference_exact_match_rate": (
            sum(row[name]["exact_match"] for row in rows) / count if count else None
        ),
        "eos_stops": sum(row[name]["eos_stopped"] for row in rows),
        "eos_stop_rate": (
            sum(row[name]["eos_stopped"] for row in rows) / count if count else None
        ),
        "generated_unknown_tokens": sum(
            row[name]["generated_unknown_tokens"] for row in rows
        ),
        "context_budget_limited_examples": sum(
            row[name]["context_budget_limited"] for row in rows
        ),
        "prompt_truncation_rate": 0.0 if count else None,
    }


def build_sft_comparison_report(
    base_checkpoint_path: str | Path,
    checkpoint_path: str | Path,
    validation_file: str | Path,
    *,
    probes_file: str | Path | None = None,
    device_name: str = "auto",
    max_new_tokens: int = 32,
    seed: int = 1337,
) -> dict[str, Any]:
    """Compare every supplied reference and boundary probe using greedy decoding."""

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    metadata = _sft_metadata(checkpoint)
    validation_fingerprint = _sha256(validation_file)
    if metadata.get("validation_fingerprint") != validation_fingerprint:
        raise ValueError("Validation file fingerprint does not match SFT checkpoint")
    base_sha256 = _sha256(base_checkpoint_path)
    if metadata.get("base_checkpoint_sha256") != base_sha256:
        raise ValueError("Base checkpoint fingerprint does not match SFT checkpoint")
    base_checkpoint = load_checkpoint(base_checkpoint_path, map_location="cpu")
    device = select_device(device_name)
    base_model, base_tokenizer, base_config = _load_model(base_checkpoint, device)
    model, tokenizer, config = _load_model(checkpoint, device)
    if base_tokenizer.to_dict() != tokenizer.to_dict():
        raise ValueError("Base and SFT tokenizer state must match")
    if asdict(base_config.model) != asdict(config.model):
        raise ValueError("Base and SFT model config must match")
    context_length = config.model.context_length
    validation = encode_conversations(
        read_conversations(validation_file), tokenizer, context_length
    )
    probes = (
        encode_conversations(read_conversations(probes_file), tokenizer, context_length)
        if probes_file is not None
        else []
    )
    base_loss = evaluate_assistant_loss(base_model, validation, device=device)
    sft_loss = evaluate_assistant_loss(model, validation, device=device)

    def compare_examples(examples: list[EncodedConversation]) -> list[dict[str, Any]]:
        rows = []
        for example in examples:
            row = {
                "id": example.id,
                "question": example.question,
                "reference": example.answer,
            }
            for name, current_model in (("base", base_model), ("sft", model)):
                answer = _generate_answer(
                    current_model,
                    tokenizer,
                    example.question,
                    context_length=context_length,
                    max_new_tokens=max_new_tokens,
                    device=device,
                    seed=seed,
                )
                answer["exact_match"] = answer["answer"] == example.answer
                row[name] = answer
            rows.append(row)
        return rows

    validation_results = compare_examples(validation)
    probe_results = compare_examples(probes)
    return {
        "format_version": 1,
        "scope": "Local TinyLLM short, single-turn dialogue experiment",
        "limitations": [
            "The validation split was used to select the checkpoint by its saved "
            "assistant loss metric; it is not an independent test set. Boundary "
            "probes were not used for training or checkpoint selection.",
            "Validation uses held-out phrasings of training intents/references; "
            "it does not establish general dialogue ability.",
            "Reference exact match measures literal agreement with one short answer; "
            "it does not measure broad answer quality or unseen-intent generalization.",
            "Loss includes only teacher-forced assistant tokens and EOS, weighted "
            "by supervised token count; user prompts and padding are excluded.",
            "Generation budgets are capped to keep the complete prompt in context. "
            "Prompts containing unknown tokens or exceeding context are rejected.",
            "All supplied validation examples and boundary probes are listed.",
        ],
        "template_version": TEMPLATE_VERSION,
        "base_checkpoint": str(Path(base_checkpoint_path).resolve()),
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "base_checkpoint_step": int(base_checkpoint["step"]),
        "checkpoint_step": int(checkpoint["step"]),
        "best_step": metadata.get("best_step"),
        "checkpoint_selection": {
            "metric": metadata.get(
                "selection_metric", "assistant_token_weighted_validation_loss"
            ),
            "validation_used_for_selection": True,
            "probes_used_for_training_or_selection": False,
            "saved_best_validation_loss": checkpoint.get("best_validation_loss"),
        },
        "base_checkpoint_sha256": base_sha256,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "tokenizer_fingerprint": checkpoint["tokenizer_fingerprint"],
        "train_fingerprint": metadata.get("train_fingerprint"),
        "validation_file": str(Path(validation_file).resolve()),
        "validation_fingerprint": validation_fingerprint,
        "probes_file": (
            str(Path(probes_file).resolve()) if probes_file is not None else None
        ),
        "probes_fingerprint": _sha256(probes_file) if probes_file is not None else None,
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
        },
        "base": {
            "assistant_validation": base_loss,
            "validation_generation": _generation_summary(validation_results, "base"),
            "probe_generation": _generation_summary(probe_results, "base"),
        },
        "sft": {
            "assistant_validation": sft_loss,
            "validation_generation": _generation_summary(validation_results, "sft"),
            "probe_generation": _generation_summary(probe_results, "sft"),
        },
        "validation_results": validation_results,
        "probe_results": probe_results,
    }


def _cell(value: object) -> str:
    return html.escape(str(value)).replace("|", "\\|").replace("\n", "<br>")


def render_markdown(report: dict[str, Any]) -> str:
    """Render all results, including short-answer and generalization limits."""

    settings = report["settings"]
    lines = [
        "# TinyLLM 最小短问答微调对比",
        "",
        "这是本地小模型的单轮短问答实验；不代表通用对话能力。",
        "训练按同一验证集的助手损失选取最佳检查点，"
        "因此该验证集不是独立测试集。边界探测不参与训练或检查点选择。",
        "验证集是训练意图和参考答案的不同问法，不能作为未见意图泛化的证据。",
        "逐字匹配只衡量与单条参考答案一致；语义合理的其他答案也可能不匹配。",
        "",
        f"- 基础模型：`{report['base_checkpoint']}`",
        f"- 微调模型：`{report['checkpoint']}`",
        f"- 本次评测检查点 step={report['checkpoint_step']}；"
        f"训练记录 best_step={report['best_step']}",
        f"- 模板：`{report['template_version']}`，设备：`{settings['device']}`",
        f"- 检查点选择指标：`{report['checkpoint_selection']['metric']}`",
        f"- 解码：greedy，seed={settings['seed']}，"
        f"上下文={settings['context_length']} tokens，"
        f"请求生成上限={settings['requested_max_new_tokens']} tokens",
        "- 每题生成预算=min(请求上限, 上下文长度−完整问题模板长度)，"
        "保留完整问题；EOS 会提前结束。所有输入均拒绝未知词元和超长样本。",
        "- 损失为助手回答及 EOS 的 token 加权交叉熵；排除问题和 padding。",
        "",
        "| 指标（验证集） | 基础模型 | SFT |",
        "| --- | ---: | ---: |",
    ]
    for metric, section, key in (
        ("助手 token loss", "assistant_validation", "loss"),
        ("监督 tokens", "assistant_validation", "supervised_tokens"),
        ("参考答案逐字匹配", "validation_generation", "reference_exact_matches"),
        ("EOS 正常停止", "validation_generation", "eos_stops"),
        ("生成未知词元", "validation_generation", "generated_unknown_tokens"),
        (
            "生成预算受上下文限制的样本",
            "validation_generation",
            "context_budget_limited_examples",
        ),
        ("问题截断率", "validation_generation", "prompt_truncation_rate"),
    ):
        values = [report[name][section][key] for name in ("base", "sft")]
        rendered = [
            f"{value:.6f}" if isinstance(value, float) else str(value)
            for value in values
        ]
        lines.append(f"| {metric} | {rendered[0]} | {rendered[1]} |")
    for title, key in (
        ("全部验证问答", "validation_results"),
        ("全部边界探测（不计入验证损失）", "probe_results"),
    ):
        lines.extend(["", f"## {title}", ""])
        if not report[key]:
            lines.append("未提供。")
            continue
        lines.extend(
            [
                "| ID / 问题 | 参考答案 | 基础模型真实输出 | SFT 真实输出 | "
                "基础 / SFT 停止方式 | 生成预算 |",
                "| --- | --- | --- | --- | --- | ---: |",
            ]
        )
        for row in report[key]:
            values = [
                f"{row['id']} / {row['question']}",
                row["reference"],
                row["base"]["raw_answer"] or "（空）",
                row["sft"]["raw_answer"] or "（空）",
                f"{row['base']['stop_reason']} / {row['sft']['stop_reason']}",
                row["sft"]["max_new_tokens"],
            ]
            lines.append("| " + " | ".join(_cell(value) for value in values) + " |")
    lines.extend(
        [
            "",
            "`<eos>` 和 `<unk>` 等特殊词元在表格中保留；JSON 同时保存解码回答、"
            "原始词元 ID、实际生成数、逐题匹配及停止原因。",
            "",
        ]
    )
    return "\n".join(lines)


def write_sft_comparison_report(
    report: dict[str, Any], output_path: str | Path, markdown_path: str | Path
) -> None:
    """Write JSON and Markdown without overwriting checkpoints or evaluation data."""

    destinations = [Path(output_path).resolve(), Path(markdown_path).resolve()]
    protected = {
        Path(report[key]).resolve()
        for key in ("base_checkpoint", "checkpoint", "validation_file", "probes_file")
        if report.get(key) is not None
    }
    if len(set(destinations)) != len(destinations) or set(destinations) & protected:
        raise ValueError("Report output paths must differ from each other and inputs")
    contents = [
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        render_markdown(report),
    ]
    for destination, content in zip(destinations, contents, strict=True):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")


def chat_from_checkpoint(
    checkpoint_path: str | Path,
    prompt: str,
    *,
    device_name: str = "auto",
    max_new_tokens: int = 32,
    seed: int = 1337,
) -> dict[str, Any]:
    """Answer one question with the checkpoint's exact SFT template."""

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    _sft_metadata(checkpoint)
    device = select_device(device_name)
    model, tokenizer, config = _load_model(checkpoint, device)
    answer = _generate_answer(
        model,
        tokenizer,
        prompt,
        context_length=config.model.context_length,
        max_new_tokens=max_new_tokens,
        device=device,
        seed=seed,
    )
    return {"question": prompt, "template_version": TEMPLATE_VERSION, **answer}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="Compare every validation question")
    compare.add_argument("--base-checkpoint", required=True)
    compare.add_argument("--checkpoint", required=True)
    compare.add_argument("--validation-file", required=True)
    compare.add_argument("--probes-file")
    compare.add_argument("--output", required=True)
    compare.add_argument("--markdown", required=True)
    chat = commands.add_parser("chat", help="Generate one short single-turn answer")
    chat.add_argument("--checkpoint", required=True)
    chat.add_argument("--prompt", required=True)
    chat.add_argument("--json", action="store_true")
    for command in (compare, chat):
        command.add_argument("--max-new-tokens", type=int, default=32)
        command.add_argument("--seed", type=int, default=1337)
        command.add_argument(
            "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
        )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "chat":
        result = chat_from_checkpoint(
            args.checkpoint,
            args.prompt,
            device_name=args.device,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        print(
            json.dumps(result, ensure_ascii=False, indent=2)
            if args.json
            else result["answer"]
        )
        return
    report = build_sft_comparison_report(
        args.base_checkpoint,
        args.checkpoint,
        args.validation_file,
        probes_file=args.probes_file,
        device_name=args.device,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    write_sft_comparison_report(report, args.output, args.markdown)
    print(
        json.dumps(
            {name: report[name] for name in ("base", "sft")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
