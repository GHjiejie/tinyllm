"""Capture an actual disposable training step for offline browser exploration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinyllm.model_trace import TRACE_REGISTRY
from tinyllm.training_trace import DEFAULT_TRAINING_REQUEST
from tinyllm.training_trace_worker import trace_training_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-id", choices=TRACE_REGISTRY, default="pretrain")
    parser.add_argument("--question", default="你好。")
    parser.add_argument("--answer", default="你好。")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    request = {
        **DEFAULT_TRAINING_REQUEST,
        "modelId": args.model_id,
        "question": args.question,
        "answer": args.answer,
        "steps": args.steps,
    }
    checkpoint, label = TRACE_REGISTRY[args.model_id]
    torch.set_num_threads(1)
    result = trace_training_checkpoint(
        args.project_root / checkpoint,
        request,
        label=label,
        checkpoint_label=checkpoint,
        source="recorded-snapshot",
    )
    output = args.output or args.project_root / "web/public/data/training-trace.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Captured {args.steps} real AdamW step(s): {output} "
        f"({output.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
