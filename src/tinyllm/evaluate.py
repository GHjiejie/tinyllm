"""Evaluate a TinyLLM checkpoint on its configured validation corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tinyllm.checkpoint import (
    load_checkpoint,
    validate_checkpoint_tokenizer,
)
from tinyllm.config import ExperimentConfig
from tinyllm.data import build_batchers
from tinyllm.model import build_model, parameter_report
from tinyllm.runtime import safe_perplexity, select_device
from tinyllm.tokenizer import tokenizer_from_dict
from tinyllm.train import evaluate_model


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    device_name: str = "auto",
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Load embedded state and return deterministic validation metrics."""

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = ExperimentConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    validate_checkpoint_tokenizer(checkpoint, tokenizer)
    model_config = config.model.with_vocab_size(tokenizer.vocab_size)
    device = select_device(device_name)
    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    _, validation_batcher, data_stats = build_batchers(
        config.data,
        tokenizer,
        context_length=model_config.context_length,
        seed=config.seed,
    )
    validation_loss = evaluate_model(
        model,
        validation_batcher,
        batch_size=config.training.batch_size,
        max_batches=max_batches or config.training.eval_batches,
        device=device,
    )
    return {
        "checkpoint": str(checkpoint_path),
        "step": int(checkpoint["step"]),
        "tokens_seen": int(checkpoint["tokens_seen"]),
        "device": str(device),
        "validation_loss": validation_loss,
        "validation_perplexity": safe_perplexity(validation_loss),
        "parameters": parameter_report(model),
        **data_stats,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument("--max-batches", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metrics = evaluate_checkpoint(
        args.checkpoint,
        device_name=args.device,
        max_batches=args.max_batches,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
