"""Run a dashboard experiment and stream actual training events as JSON lines."""

from __future__ import annotations

import argparse
import io
import json
import random
import tempfile
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tinyllm.checkpoint import restore_random_state
from tinyllm.config import load_experiment_config
from tinyllm.generate import generate_tokens
from tinyllm.tokenizer import Tokenizer
from tinyllm.tokenizer.train import train_tokenizer
from tinyllm.train import train_experiment


def _emit(event: str, **payload: Any) -> None:
    print(json.dumps({"event": event, **payload}, ensure_ascii=False), flush=True)


def _random_state() -> dict[str, Any]:
    """Snapshot every global generator touched by generation's set_seed call."""

    return {
        "python_random_state": random.getstate(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "mps_random_state": (
            torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
        ),
    }


def make_preview_callback(
    *,
    context_length: int,
    prompt: str,
    preview_tokens: int,
    seed: int,
    stop_requested: Callable[[], bool],
) -> Callable[[nn.Module, Tokenizer, int], None]:
    """Make a preview hook that leaves model mode and training RNG untouched."""

    def preview(model: nn.Module, tokenizer: Tokenizer, step: int) -> None:
        if stop_requested():
            return
        was_training = model.training
        try:
            state = _random_state()
            try:
                result = generate_tokens(
                    model,
                    tokenizer,
                    prompt,
                    context_length=context_length,
                    max_new_tokens=preview_tokens,
                    device=next(model.parameters()).device,
                    temperature=0.8,
                    top_k=min(20, tokenizer.vocab_size),
                    top_p=0.95,
                    seed=seed,
                )
            finally:
                model.train(was_training)
                restore_random_state(state)
        except Exception as exc:
            _emit("sample_error", step=step, message=str(exc))
            return
        _emit(
            "sample",
            step=step,
            prompt=prompt,
            text=result.text,
            new_text=result.new_text,
            new_token_count=len(result.new_token_ids),
            used_kv_cache=result.used_kv_cache,
            cache_bytes=result.peak_kv_cache_bytes,
        )

    return preview


def run_worker(run_dir: str | Path) -> Path:
    """Read a server-prepared experiment and return its final checkpoint."""

    directory = Path(run_dir).resolve()
    config_path = directory / "config.yaml"
    config = load_experiment_config(config_path)
    request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise ValueError("request.json must contain an object")
    prompt = request.get("previewPrompt", "研究员")
    preview_tokens = request.get("previewTokens", 24)
    seed = request.get("seed", config.seed)
    tokenizer_corpus = request.get("tokenizerCorpusText")
    if not isinstance(prompt, str):
        raise ValueError("previewPrompt must be a string")
    if (
        not isinstance(preview_tokens, int)
        or isinstance(preview_tokens, bool)
        or preview_tokens < 0
    ):
        raise ValueError("previewTokens must be a nonnegative integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if tokenizer_corpus is not None:
        if (
            not isinstance(tokenizer_corpus, str)
            or not 2 <= len(tokenizer_corpus) <= 2_000_000
        ):
            raise ValueError("tokenizerCorpusText must contain 2 to 2000000 characters")
        tokenizer_corpus = tokenizer_corpus.replace("\r\n", "\n").replace("\r", "\n")
        if len(tokenizer_corpus) < 2:
            raise ValueError("tokenizerCorpusText must contain at least 2 characters")

    def stop_requested() -> bool:
        return (directory / "STOP").exists()

    # The tokenizer command prints a standalone report without an event name;
    # keep worker stdout reserved for the dashboard event protocol.
    with redirect_stdout(io.StringIO()):
        if tokenizer_corpus is None:
            train_tokenizer(config_path)
        else:
            # Reuse the tokenizer trainer's raw-text split without changing the
            # experiment's actual training/validation corpus or effective config.
            with tempfile.TemporaryDirectory(
                prefix=".tokenizer-reference-", dir=directory
            ) as temporary:
                reference_dir = Path(temporary)
                reference_path = reference_dir / "reference.txt"
                reference_path.write_text(tokenizer_corpus, encoding="utf-8")
                reference_config = config.to_dict()
                reference_config["data"].update(
                    train_files=[str(reference_path)],
                    validation_files=[],
                    validation_fraction=0.1,
                    encoding="utf-8",
                )
                reference_config_path = reference_dir / "config.yaml"
                reference_config_path.write_text(
                    json.dumps(reference_config, ensure_ascii=False), encoding="utf-8"
                )
                train_tokenizer(reference_config_path)
    return train_experiment(
        config_path,
        stop_requested=stop_requested,
        on_validation=make_preview_callback(
            context_length=config.model.context_length,
            prompt=prompt,
            preview_tokens=preview_tokens,
            seed=seed,
            stop_requested=stop_requested,
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", required=True, help="Prepared experiment directory"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run_worker(args.run_dir)
    except Exception as exc:
        _emit("worker_error", message=str(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
