"""Train a Bigram or TinyGPT language model from a YAML experiment config."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from tinyllm.checkpoint import (
    git_revision,
    load_checkpoint,
    restore_random_state,
    resume_environment,
    resume_signature,
    save_checkpoint,
    tokenizer_fingerprint,
    validate_checkpoint_data,
    validate_checkpoint_tokenizer,
    validate_resume_environment,
    validate_resume_signature,
    validate_train_batcher_rng_state,
)
from tinyllm.config import ExperimentConfig, TrainingConfig, load_experiment_config
from tinyllm.data import TokenBatcher, build_batchers
from tinyllm.experiment import canonical_sha256
from tinyllm.model import architecture_report, build_model, parameter_report
from tinyllm.runtime import (
    JsonlLogger,
    device_memory_bytes,
    peak_device_memory_bytes,
    reset_peak_device_memory,
    safe_perplexity,
    select_device,
    set_seed,
    synchronize,
)
from tinyllm.tokenizer import Tokenizer, load_tokenizer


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
    allow_legacy_resume: bool = False,
    stop_after_step: int | None = None,
    stop_requested: Callable[[], bool] | None = None,
    on_validation: Callable[[nn.Module, Tokenizer, int], None] | None = None,
) -> Path:
    """Train with optional cooperative stopping and post-validation previews."""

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
    current_resume_environment = resume_environment(
        device, next(model.parameters()).dtype
    )
    start_step = 0
    tokens_seen = 0
    best_validation_loss: float | None = None
    exact_resume: bool | None = None
    data_identity_verified: bool | None = None
    resume_validation_errors: list[str] = []

    if resume is not None:
        checkpoint = load_checkpoint(resume, map_location="cpu")
        validate_checkpoint_tokenizer(checkpoint, tokenizer)
        checkpoint_config = ExperimentConfig.from_dict(checkpoint["config"])
        checkpoint_model_config = checkpoint_config.model.with_vocab_size(
            tokenizer.vocab_size
        )
        if asdict(checkpoint_model_config) != effective_config["model"]:
            raise ValueError(
                "Checkpoint model configuration does not match current configuration"
            )
        checkpoint_step = int(checkpoint["step"])
        if checkpoint_step > config.training.max_steps:
            raise ValueError(
                "Checkpoint step exceeds the configured training.max_steps"
            )
        checkpoint_version = int(checkpoint["format_version"])
        batcher_state: torch.Tensor | None = None
        if checkpoint_version >= 2:
            validate_checkpoint_data(checkpoint, data_fingerprint)
            data_identity_verified = True
            exact_validations = (
                lambda: validate_resume_signature(checkpoint, current_resume_signature),
                lambda: validate_resume_environment(
                    checkpoint, current_resume_environment
                ),
            )
            for validation in exact_validations:
                try:
                    validation()
                except ValueError as exc:
                    resume_validation_errors.append(str(exc))
            try:
                batcher_state = validate_train_batcher_rng_state(checkpoint)
            except ValueError as exc:
                resume_validation_errors.append(str(exc))
            if resume_validation_errors and not allow_non_exact_resume:
                raise ValueError("; ".join(resume_validation_errors))
            exact_resume = not resume_validation_errors
        else:
            if not allow_legacy_resume:
                raise ValueError(
                    "Legacy checkpoint has no data identity proof; pass "
                    "--allow-legacy-resume to continue explicitly"
                )
            exact_resume = False
            data_identity_verified = False
            resume_validation_errors.append(
                "Legacy checkpoint has no data fingerprint or exact-resume signature"
            )
            legacy_state = checkpoint.get("extra_state", {}).get(
                "train_batcher_rng_state"
            )
            if isinstance(legacy_state, torch.Tensor):
                batcher_state = legacy_state.cpu()
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        _optimizer_to(optimizer, device)
        start_step = checkpoint_step
        tokens_seen = int(checkpoint["tokens_seen"])
        best_validation_loss = checkpoint.get("best_validation_loss")
        restore_random_state(checkpoint)
        if batcher_state is not None:
            train_batcher.set_rng_state(batcher_state)

    checkpoint_dir = Path(config.training.checkpoint_dir)
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    model.train()
    report = parameter_report(model)
    architecture = architecture_report(model)
    config_sha256 = canonical_sha256(effective_config)
    experiment_metrics: dict[str, Any] = {}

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
            resume_environment_value=current_resume_environment,
            train_batcher_rng_state=train_batcher.rng_state(),
            best_validation_loss=best_validation_loss,
            extra_state={
                "experiment_metrics": dict(experiment_metrics),
                "parameters": report,
                "architecture": architecture,
                "config_sha256": config_sha256,
                "python_version": sys.version.split()[0],
            },
        )

    run_started_at = time.perf_counter()
    last_log_time = run_started_at
    tokens_since_log = 0
    peak_memory_bytes: int | None = None
    reset_peak_device_memory(device)
    final_step = start_step
    stopped = False
    with JsonlLogger(config.training.log_path) as logger:
        logger.log(
            "run_start",
            experiment=config.name,
            device=str(device),
            dtype=str(next(model.parameters()).dtype),
            start_step=start_step,
            exact_resume=exact_resume,
            data_identity_verified=data_identity_verified,
            resume_validation_errors=resume_validation_errors,
            parameters=report,
            architecture=architecture,
            effective_config=effective_config,
            config_sha256=config_sha256,
            tokenizer_fingerprint=tokenizer_fingerprint(tokenizer),
            git_revision=git_revision(),
            python_version=sys.version.split()[0],
            torch_version=str(torch.__version__),
            **data_stats,
        )
        for step in range(start_step + 1, final_target_step + 1):
            if stop_requested is not None and stop_requested():
                stopped = True
                break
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
                loss_value = float(loss.detach())
                throughput = tokens_since_log / elapsed
                memory_bytes = device_memory_bytes(device)
                backend_peak = peak_device_memory_bytes(device)
                if backend_peak is not None:
                    peak_memory_bytes = max(peak_memory_bytes or 0, backend_peak)
                experiment_metrics.update(
                    train_loss=loss_value,
                    train_perplexity=safe_perplexity(loss_value),
                    training_tokens_per_second=throughput,
                    peak_device_memory_bytes=peak_memory_bytes,
                )
                logger.log(
                    "train",
                    step=step,
                    tokens_seen=tokens_seen,
                    loss=loss_value,
                    perplexity=safe_perplexity(loss_value),
                    learning_rate=learning_rate,
                    gradient_norm=float(gradient_norm),
                    tokens_per_second=throughput,
                    device_memory_bytes=memory_bytes,
                    peak_device_memory_bytes=peak_memory_bytes,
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
                validation_perplexity = safe_perplexity(validation_loss)
                experiment_metrics.update(
                    validation_loss=validation_loss,
                    validation_perplexity=validation_perplexity,
                )
                if improved:
                    persist(best_path, step)
                logger.log(
                    "validation",
                    step=step,
                    loss=validation_loss,
                    perplexity=validation_perplexity,
                    best_loss=best_validation_loss,
                    improved=improved,
                )
                if on_validation is not None:
                    on_validation(model, tokenizer, step)

            if step % config.training.checkpoint_interval == 0:
                persist(latest_path, step)

        wall_clock_seconds = time.perf_counter() - run_started_at
        experiment_metrics.update(
            tokens_seen=tokens_seen,
            wall_clock_seconds=wall_clock_seconds,
        )
        persist(latest_path, final_step)
        logger.log(
            "run_end",
            step=final_step,
            tokens_seen=tokens_seen,
            best_validation_loss=best_validation_loss,
            wall_clock_seconds=wall_clock_seconds,
            checkpoint=str(latest_path),
            stopped=stopped,
        )
    return latest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    parser.add_argument("--resume", help="Checkpoint path to resume")
    parser.add_argument(
        "--allow-non-exact-resume",
        action="store_true",
        help="Allow changed trajectory config or incomplete v2 resume evidence",
    )
    parser.add_argument(
        "--allow-legacy-resume",
        action="store_true",
        help="Allow a v0.1 checkpoint without data identity proof",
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
        allow_legacy_resume=args.allow_legacy_resume,
        stop_after_step=args.stop_after_step,
    )


if __name__ == "__main__":
    main()
