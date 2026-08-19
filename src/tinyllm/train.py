"""Train a Bigram or TinyGPT language model from a YAML experiment config."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from tinyllm.checkpoint import (
    load_checkpoint,
    restore_random_state,
    resume_signature,
    save_checkpoint,
    validate_checkpoint_data,
    validate_checkpoint_tokenizer,
    validate_resume_signature,
)
from tinyllm.config import ExperimentConfig, TrainingConfig, load_experiment_config
from tinyllm.data import TokenBatcher, build_batchers
from tinyllm.model import build_model, parameter_report
from tinyllm.runtime import (
    JsonlLogger,
    device_memory_bytes,
    safe_perplexity,
    select_device,
    set_seed,
    synchronize,
)
from tinyllm.tokenizer import load_tokenizer


def language_model_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Flatten batch and time dimensions for next-token cross entropy."""

    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError("Expected logits [B, T, V] and targets [B, T]")
    if logits.shape[:2] != targets.shape:
        raise ValueError("Logits and targets batch/time dimensions must match")
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.AdamW:
    """Apply weight decay to matrix weights but not bias/norm vectors."""

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )


def learning_rate_at_step(step: int, config: TrainingConfig) -> float:
    """Return constant or warmup-plus-cosine learning rate."""

    if config.warmup_steps and step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    if config.lr_schedule == "constant":
        return config.learning_rate
    decay_steps = max(1, config.max_steps - config.warmup_steps)
    progress = min(1.0, max(0.0, (step - config.warmup_steps) / decay_steps))
    coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_learning_rate + coefficient * (
        config.learning_rate - config.min_learning_rate
    )


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    batcher: TokenBatcher,
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> float:
    """Calculate a token-weighted deterministic validation loss."""

    was_training = model.training
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for inputs, targets in batcher.sequential_batches(
        batch_size, max_batches=max_batches, device=device
    ):
        loss = language_model_loss(model(inputs), targets)
        tokens = targets.numel()
        loss_sum += float(loss) * tokens
        token_count += tokens
    model.train(was_training)
    if token_count == 0:
        raise ValueError("Validation set produced no batches")
    return loss_sum / token_count


def _optimizer_to(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                state[name] = value.to(device)


def _effective_config(config: ExperimentConfig, model_config: Any) -> dict[str, Any]:
    payload = config.to_dict()
    payload["model"] = asdict(model_config)
    return payload


def train_experiment(
    config_path: str | Path,
    *,
    resume: str | Path | None = None,
    allow_non_exact_resume: bool = False,
    stop_after_step: int | None = None,
) -> Path:
    """Run the configured experiment and return the latest checkpoint path."""

    config = load_experiment_config(config_path)
    tokenizer = load_tokenizer(config.tokenizer.path)
    model_config = config.model.with_vocab_size(tokenizer.vocab_size)
    effective_config = _effective_config(config, model_config)
    device = select_device(config.training.device)
    set_seed(config.seed)
    train_batcher, validation_batcher, data_stats = build_batchers(
        config.data,
        tokenizer,
        context_length=model_config.context_length,
        seed=config.seed,
    )
    data_fingerprint = str(data_stats["data_fingerprint"])
    current_resume_signature = resume_signature(effective_config)
    model = build_model(model_config).to(device)
    optimizer = build_optimizer(model, config.training)
    start_step = 0
    tokens_seen = 0
    best_validation_loss: float | None = None
    exact_resume: bool | None = None

    if resume is not None:
        checkpoint = load_checkpoint(resume, map_location="cpu")
        validate_checkpoint_tokenizer(checkpoint, tokenizer)
        checkpoint_model_config = checkpoint["config"].get("model")
        if checkpoint_model_config != effective_config["model"]:
            raise ValueError(
                "Checkpoint model configuration does not match current configuration"
            )
        checkpoint_version = int(checkpoint["format_version"])
        if checkpoint_version >= 2:
            validate_checkpoint_data(checkpoint, data_fingerprint)
            try:
                validate_resume_signature(checkpoint, current_resume_signature)
                exact_resume = True
            except ValueError:
                if not allow_non_exact_resume:
                    raise
                exact_resume = False
        else:
            if not allow_non_exact_resume:
                raise ValueError(
                    "Legacy checkpoint cannot be exactly resumed; pass "
                    "--allow-non-exact-resume to continue without data identity proof"
                )
            exact_resume = False
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        _optimizer_to(optimizer, device)
        start_step = int(checkpoint["step"])
        tokens_seen = int(checkpoint["tokens_seen"])
        best_validation_loss = checkpoint.get("best_validation_loss")
        restore_random_state(checkpoint)
        batcher_state = checkpoint.get("extra_state", {}).get("train_batcher_rng_state")
        if batcher_state is not None:
            train_batcher.set_rng_state(batcher_state)

    checkpoint_dir = Path(config.training.checkpoint_dir)
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    model.train()
    report = parameter_report(model)

    if stop_after_step is not None:
        if not 1 <= stop_after_step <= config.training.max_steps:
            raise ValueError("stop_after_step must be in [1, training.max_steps]")
        final_target_step = stop_after_step
    else:
        final_target_step = config.training.max_steps

    def persist(path: Path, step: int) -> None:
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            step=step,
            tokens_seen=tokens_seen,
            config=effective_config,
            tokenizer=tokenizer,
            tokenizer_path=Path(config.tokenizer.path),
            data_fingerprint=data_fingerprint,
            resume_signature_value=current_resume_signature,
            best_validation_loss=best_validation_loss,
            extra_state={"train_batcher_rng_state": train_batcher.rng_state()},
        )

    last_log_time = time.perf_counter()
    tokens_since_log = 0
    final_step = start_step
    with JsonlLogger(config.training.log_path) as logger:
        logger.log(
            "run_start",
            experiment=config.name,
            device=str(device),
            dtype=str(next(model.parameters()).dtype),
            start_step=start_step,
            exact_resume=exact_resume,
            parameters=report,
            **data_stats,
        )
        for step in range(start_step + 1, final_target_step + 1):
            final_step = step
            learning_rate = learning_rate_at_step(step, config.training)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            inputs, targets = train_batcher.sample(
                config.training.batch_size, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            loss = language_model_loss(model(inputs), targets)
            loss.backward()
            max_norm = (
                config.training.gradient_clip
                if config.training.gradient_clip is not None
                else math.inf
            )
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=max_norm
            )
            optimizer.step()
            batch_tokens = targets.numel()
            tokens_seen += batch_tokens
            tokens_since_log += batch_tokens

            should_log = step == 1 or step % config.training.log_interval == 0
            if should_log:
                synchronize(device)
                now = time.perf_counter()
                elapsed = max(now - last_log_time, 1e-12)
                logger.log(
                    "train",
                    step=step,
                    tokens_seen=tokens_seen,
                    loss=float(loss.detach()),
                    perplexity=safe_perplexity(float(loss.detach())),
                    learning_rate=learning_rate,
                    gradient_norm=float(gradient_norm),
                    tokens_per_second=tokens_since_log / elapsed,
                    device_memory_bytes=device_memory_bytes(device),
                )
                last_log_time = now
                tokens_since_log = 0

            should_evaluate = (
                step == 1
                or step % config.training.eval_interval == 0
                or step == config.training.max_steps
            )
            if should_evaluate:
                validation_loss = evaluate_model(
                    model,
                    validation_batcher,
                    batch_size=config.training.batch_size,
                    max_batches=config.training.eval_batches,
                    device=device,
                )
                improved = (
                    best_validation_loss is None
                    or validation_loss < best_validation_loss
                )
                if improved:
                    best_validation_loss = validation_loss
                    persist(best_path, step)
                logger.log(
                    "validation",
                    step=step,
                    loss=validation_loss,
                    perplexity=safe_perplexity(validation_loss),
                    best_loss=best_validation_loss,
                    improved=improved,
                )

            if step % config.training.checkpoint_interval == 0:
                persist(latest_path, step)

        persist(latest_path, final_step)
        logger.log(
            "run_end",
            step=final_step,
            tokens_seen=tokens_seen,
            best_validation_loss=best_validation_loss,
            checkpoint=str(latest_path),
        )
    return latest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    parser.add_argument("--resume", help="Checkpoint path to resume")
    parser.add_argument(
        "--allow-non-exact-resume",
        action="store_true",
        help="Allow changed trajectory config or a legacy checkpoint",
    )
    parser.add_argument(
        "--stop-after-step",
        type=int,
        help="Stop early while retaining max_steps in the resume signature",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_experiment(
        args.config,
        resume=args.resume,
        allow_non_exact_resume=args.allow_non_exact_resume,
        stop_after_step=args.stop_after_step,
    )


if __name__ == "__main__":
    main()
