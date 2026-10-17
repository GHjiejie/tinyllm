"""Minimal full-parameter, single-turn dialogue supervised fine-tuning.

This is a new optimization run initialized from base weights, not a pretraining
resume. Token IDs, model shapes and context length remain unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from tinyllm.checkpoint import (
    load_checkpoint,
    resume_environment,
    save_checkpoint,
    tokenizer_fingerprint,
    validate_checkpoint_tokenizer,
)
from tinyllm.config import DataConfig, ExperimentConfig, TokenizerConfig, TrainingConfig
from tinyllm.experiment import canonical_sha256
from tinyllm.model import build_model, parameter_report
from tinyllm.runtime import JsonlLogger, select_device, set_seed, synchronize
from tinyllm.sft_data import (
    TEMPLATE_VERSION,
    EncodedConversation,
    collate_examples,
    encode_conversations,
    read_conversations,
    validate_disjoint_splits,
)
from tinyllm.tokenizer import tokenizer_from_dict
from tinyllm.train import build_optimizer, language_model_loss, learning_rate_at_step


def file_sha256(path: str | Path) -> str:
    """Hash source bytes for the base and dataset provenance."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class SFTConfig:
    """Settings for a fresh full fine-tuning run; no implicit resume."""

    base_checkpoint: str
    train_file: str
    validation_file: str
    output_dir: str
    max_steps: int = 600
    batch_size: int = 8
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-5
    warmup_steps: int = 20
    weight_decay: float = 0.01
    eval_interval: int = 50
    seed: int = 1337
    device: str = "auto"
    loss_weighting: str = "token"

    def training_config(self) -> TrainingConfig:
        if self.loss_weighting not in {"token", "example"}:
            raise ValueError("loss_weighting must be token or example")
        config = TrainingConfig(
            batch_size=self.batch_size,
            max_steps=self.max_steps,
            learning_rate=self.learning_rate,
            min_learning_rate=self.min_learning_rate,
            warmup_steps=self.warmup_steps,
            weight_decay=self.weight_decay,
            gradient_clip=1.0,
            lr_schedule="cosine",
            eval_interval=self.eval_interval,
            log_interval=min(10, self.eval_interval),
            checkpoint_interval=self.eval_interval,
            checkpoint_dir=str(Path(self.output_dir) / "checkpoints"),
            log_path=str(Path(self.output_dir) / "metrics.jsonl"),
            device=self.device,
        )
        config.validate()
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        for value in (self.learning_rate, self.min_learning_rate, self.weight_decay):
            if not math.isfinite(value):
                raise ValueError("SFT optimizer settings must be finite")
        return config


def assistant_training_loss(
    logits: torch.Tensor, labels: torch.Tensor, weighting: str = "token"
) -> torch.Tensor:
    """Give each answer equal weight, or retain token-weighted legacy behavior."""

    if weighting == "token":
        return language_model_loss(logits, labels)
    if weighting != "example":
        raise ValueError("loss_weighting must be token or example")
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("Expected matching logits [B, T, V] and labels [B, T]")
    counts = labels.ne(-100).sum(dim=1)
    if bool(counts.eq(0).any().item()):
        raise ValueError("Each SFT example must have supervised assistant targets")
    losses = F.cross_entropy(
        logits.transpose(1, 2), labels, ignore_index=-100, reduction="none"
    )
    return (losses.sum(dim=1) / counts).mean()


@torch.inference_mode()
def evaluate_sft(
    model: nn.Module,
    examples: list[EncodedConversation],
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate all examples, weighted by assistant content/EOS target count."""

    if not examples or batch_size < 1:
        raise ValueError("SFT evaluation requires examples and a positive batch size")
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    example_loss_sum = 0.0
    supervised_tokens = 0
    try:
        for start in range(0, len(examples), batch_size):
            inputs, labels = collate_examples(
                examples[start : start + batch_size], device
            )
            count = int(labels.ne(-100).sum().item())
            if count == 0:
                raise ValueError("SFT batch has no supervised targets")
            logits = model(inputs)
            loss_value = float(language_model_loss(logits, labels))
            if not math.isfinite(loss_value):
                raise RuntimeError("Non-finite SFT evaluation loss")
            loss_sum += loss_value * count
            batch_examples = min(batch_size, len(examples) - start)
            example_loss_sum += (
                float(assistant_training_loss(logits, labels, "example"))
                * batch_examples
            )
            supervised_tokens += count
    finally:
        model.train(was_training)
    return {
        "loss": loss_sum / supervised_tokens,
        "example_loss": example_loss_sum / len(examples),
        "supervised_tokens": supervised_tokens,
        "examples": len(examples),
    }


def train_sft(settings: SFTConfig) -> Path:
    """Initialize from base weights and save separate best/latest SFT checkpoints."""

    training = settings.training_config()
    output = Path(settings.output_dir).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("SFT output directory must be new or empty")
    base_path = Path(settings.base_checkpoint).resolve()
    base_sha256 = file_sha256(base_path)
    base = load_checkpoint(base_path)
    base_config = ExperimentConfig.from_dict(base["config"])
    if base_config.model.type != "gpt":
        raise ValueError("Dialogue SFT requires a TinyGPT base checkpoint")
    tokenizer = tokenizer_from_dict(base["tokenizer"])
    validate_checkpoint_tokenizer(base, tokenizer)
    model_config = base_config.model.with_vocab_size(tokenizer.vocab_size)
    train_sha256 = file_sha256(settings.train_file)
    validation_sha256 = file_sha256(settings.validation_file)
    train_records = read_conversations(settings.train_file)
    validation_records = read_conversations(settings.validation_file)
    validate_disjoint_splits(train_records, validation_records)
    train_examples = encode_conversations(
        train_records, tokenizer, model_config.context_length
    )
    validation_examples = encode_conversations(
        validation_records, tokenizer, model_config.context_length
    )
    if (
        file_sha256(settings.train_file) != train_sha256
        or file_sha256(settings.validation_file) != validation_sha256
    ):
        raise ValueError("SFT data changed while reading the source examples")
    device = select_device(settings.device)
    set_seed(settings.seed)
    model = build_model(model_config).to(device)
    model.load_state_dict(base["model_state"], strict=True)
    # Deliberately do not load the base optimizer, counters, best loss or RNG.
    optimizer = build_optimizer(model, training)
    sampler = torch.Generator(device="cpu").manual_seed(settings.seed)

    output.mkdir(parents=True, exist_ok=True)
    for source, name, expected in (
        (settings.train_file, "train.jsonl", train_sha256),
        (settings.validation_file, "validation.jsonl", validation_sha256),
    ):
        shutil.copyfile(source, output / name)
        if file_sha256(output / name) != expected:
            raise ValueError("SFT source changed while taking the data snapshot")
    tokenizer.save(output / "tokenizer.json")
    config = ExperimentConfig(
        name="short-qa-sft",
        seed=settings.seed,
        data=DataConfig(
            train_files=(str(output / "train.jsonl"),),
            validation_files=(str(output / "validation.jsonl"),),
            validation_fraction=0.0,
            add_eos_between_documents=False,
            cache_enabled=False,
        ),
        tokenizer=TokenizerConfig(
            type=base_config.tokenizer.type, path=str(output / "tokenizer.json")
        ),
        model=model_config,
        training=training,
    ).to_dict()
    contract: dict[str, Any] = {
        "schema_version": 1,
        "template_version": TEMPLATE_VERSION,
        "mode": "full",
        "loss_scope": "assistant",
        "loss_weighting": settings.loss_weighting,
        "selection_metric": (
            "assistant_example_mean_validation_loss"
            if settings.loss_weighting == "example"
            else "assistant_token_weighted_validation_loss"
        ),
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": base_sha256,
        "base_step": int(base["step"]),
        "base_tokens_seen": int(base["tokens_seen"]),
        "train_fingerprint": train_sha256,
        "validation_fingerprint": validation_sha256,
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "resume_supported": False,
        "context_policy": "reject_overlong_complete_conversations",
        "padding_policy": "right_eos_inputs_ignored_labels",
    }
    data_fingerprint = canonical_sha256(
        {
            "stage": "sft",
            "template": TEMPLATE_VERSION,
            "tokenizer": tokenizer_fingerprint(tokenizer),
            "train": train_sha256,
            "validation": validation_sha256,
        }
    )
    signature = canonical_sha256({"config": config, "sft": contract})
    (output / "run.json").write_text(
        json.dumps(
            {"settings": asdict(settings), "config": config, "sft": contract},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    initial_train = evaluate_sft(
        model, train_examples, batch_size=training.batch_size, device=device
    )
    initial_validation = evaluate_sft(
        model, validation_examples, batch_size=training.batch_size, device=device
    )
    selection_key = "example_loss" if settings.loss_weighting == "example" else "loss"
    best_loss = initial_validation[selection_key]
    best_step = 0
    tokens_seen = 0
    supervised_tokens_seen = 0
    examples_seen = 0
    environment = resume_environment(device, next(model.parameters()).dtype)
    latest = output / "checkpoints" / "latest.pt"
    best = output / "checkpoints" / "best.pt"

    def persist(path: Path, step: int) -> None:
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            step=step,
            tokens_seen=tokens_seen,
            config=config,
            tokenizer=tokenizer,
            tokenizer_path=output / "tokenizer.json",
            data_fingerprint=data_fingerprint,
            resume_signature_value=signature,
            resume_environment_value=environment,
            train_batcher_rng_state=sampler.get_state(),
            best_validation_loss=best_loss,
            extra_state={
                "sft": {
                    **contract,
                    "best_step": best_step,
                    "input_tokens_seen": tokens_seen,
                    "supervised_tokens_seen": supervised_tokens_seen,
                    "examples_seen": examples_seen,
                }
            },
        )

    started = time.perf_counter()
    order: list[int] = []
    cursor = 0
    persist(best, 0)
    model.train()
    with JsonlLogger(training.log_path) as logger:
        logger.log(
            "sft_start",
            **contract,
            device=str(device),
            parameters=parameter_report(model),
            initial_train=initial_train,
            initial_validation=initial_validation,
            effective_config=config,
        )
        for step in range(1, training.max_steps + 1):
            if cursor >= len(order):
                order = torch.randperm(len(train_examples), generator=sampler).tolist()
                cursor = 0
            indices = order[cursor : cursor + training.batch_size]
            cursor += len(indices)
            batch = [train_examples[index] for index in indices]
            inputs, labels = collate_examples(batch, device)
            learning_rate = learning_rate_at_step(step, training)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            loss = assistant_training_loss(
                model(inputs), labels, settings.loss_weighting
            )
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"Non-finite SFT loss at step {step}")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            tokens_seen += sum(len(example.input_ids) for example in batch)
            supervised_tokens_seen += int(labels.ne(-100).sum().item())
            examples_seen += len(batch)
            if step == 1 or step % training.log_interval == 0:
                logger.log(
                    "sft_train",
                    step=step,
                    loss=float(loss.detach()),
                    learning_rate=learning_rate,
                    gradient_norm=float(gradient_norm),
                    input_tokens_seen=tokens_seen,
                    supervised_tokens_seen=supervised_tokens_seen,
                    examples_seen=examples_seen,
                )
            if step % training.eval_interval == 0 or step == training.max_steps:
                metrics = evaluate_sft(
                    model,
                    validation_examples,
                    batch_size=training.batch_size,
                    device=device,
                )
                if metrics[selection_key] < best_loss:
                    best_loss = metrics[selection_key]
                    best_step = step
                    persist(best, step)
                persist(latest, step)
                logger.log(
                    "sft_validation",
                    step=step,
                    **metrics,
                    best_loss=best_loss,
                    best_step=best_step,
                )
        final_train = evaluate_sft(
            model, train_examples, batch_size=training.batch_size, device=device
        )
        synchronize(device)
        if file_sha256(base_path) != base_sha256:
            raise RuntimeError("Base checkpoint changed during the SFT run")
        summary = {
            **contract,
            "step": training.max_steps,
            "best_step": best_step,
            "best_validation_loss": best_loss,
            "initial_train": initial_train,
            "initial_validation": initial_validation,
            "final_train": final_train,
            "final_validation": metrics,
            "input_tokens_seen": tokens_seen,
            "supervised_tokens_seen": supervised_tokens_seen,
            "examples_seen": examples_seen,
            "equivalent_dataset_passes": examples_seen / len(train_examples),
            "wall_clock_seconds": time.perf_counter() - started,
            "device": str(device),
            "base_unchanged": True,
            "best_checkpoint": str(best),
            "latest_checkpoint": str(latest),
        }
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        logger.log("sft_end", **summary)
    return best


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Start a separate full SFT run")
    for name in ("base-checkpoint", "train-file", "validation-file", "output-dir"):
        train.add_argument(f"--{name}", required=True)
    train.add_argument("--max-steps", type=int, default=600)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--min-learning-rate", type=float, default=1e-5)
    train.add_argument("--warmup-steps", type=int, default=20)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--eval-interval", type=int, default=50)
    train.add_argument("--seed", type=int, default=1337)
    train.add_argument(
        "--loss-weighting", choices=("token", "example"), default="token"
    )
    train.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "cuda", "mps")
    )
    arguments = vars(parser.parse_args(argv))
    arguments.pop("command")
    path = train_sft(SFTConfig(**arguments))
    print(json.dumps({"best_checkpoint": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
