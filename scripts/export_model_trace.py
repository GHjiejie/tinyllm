"""Export one real forward pass for browsing without a local model server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinyllm.model_trace import TRACE_REGISTRY
from tinyllm.model_trace_worker import trace_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--model-id", choices=TRACE_REGISTRY, default="sft-instructions"
    )
    parser.add_argument("--text", default="你好。")
    parser.add_argument("--mode", choices=("chat", "text"), default="chat")
    parser.add_argument("--token-index", type=int)
    args = parser.parse_args()
    checkpoint, label = TRACE_REGISTRY[args.model_id]
    torch.set_num_threads(1)
    result = trace_checkpoint(
        args.project_root / checkpoint,
        model_id=args.model_id,
        label=label,
        text=args.text,
        mode=args.mode,
        token_index=args.token_index,
        checkpoint_label=checkpoint,
        source="recorded-snapshot",
    )
    output = args.output or args.project_root / "web/public/data/model-trace.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Captured {len(result['input']['ids'])} tokens, "
        f"{len(result['layers'])} real layers: {output} "
        f"({output.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
