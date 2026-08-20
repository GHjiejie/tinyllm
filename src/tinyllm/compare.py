"""Compare trained TinyLLM runs using portable identity and runtime metrics."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tinyllm.checkpoint import load_checkpoint, validate_checkpoint_tokenizer
from tinyllm.config import ExperimentConfig
from tinyllm.experiment import checkpoint_run_record
from tinyllm.generate import generate_tokens
from tinyllm.model import build_model
from tinyllm.runtime import select_device, synchronize
from tinyllm.tokenizer import Tokenizer, tokenizer_from_dict

COMPARISON_FORMAT_VERSION = 1


def parse_run_specifications(specifications: list[str]) -> list[tuple[str, Path]]:
    """Parse repeatable NAME=CHECKPOINT arguments and reject ambiguity."""

    if len(specifications) < 2:
        raise ValueError("At least two --run NAME=CHECKPOINT values are required")
    parsed: list[tuple[str, Path]] = []
    names: set[str] = set()
    for specification in specifications:
        if "=" not in specification:
            raise ValueError(
                f"Invalid --run value {specification!r}; expected NAME=PATH"
            )
        name, path_text = specification.split("=", 1)
        name = name.strip()
        path_text = path_text.strip()
        if not name or not path_text:
            raise ValueError(
                f"Invalid --run value {specification!r}; expected NAME=PATH"
            )
        if name in names:
            raise ValueError(f"Duplicate run name: {name}")
        names.add(name)
        parsed.append((name, Path(path_text)))
    return parsed


def _default_prompt(tokenizer: Tokenizer) -> tuple[str, bool]:
    special_ids = set(tokenizer.special_token_ids.values())
    for token_id in range(tokenizer.vocab_size):
        if token_id in special_ids:
            continue
        text = tokenizer.decode([token_id], errors="replace")
        if text:
            return text, False
    if tokenizer.bos_id is not None:
        return "", True
    raise ValueError("Tokenizer has no usable token for the comparison prompt")


def _benchmark_generation(
    checkpoint_path: Path,
    *,
    device_name: str,
    prompt: str | None,
    max_new_tokens: int,
) -> dict[str, Any]:
    if max_new_tokens <= 0:
        raise ValueError("Comparison max_new_tokens must be positive")
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = ExperimentConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    validate_checkpoint_tokenizer(checkpoint, tokenizer)
    model_config = config.model.with_vocab_size(tokenizer.vocab_size)
    device = select_device(device_name)
    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    selected_prompt, add_bos = (
        _default_prompt(tokenizer) if prompt is None else (prompt, False)
    )

    # Warm up the selected backend without including model/checkpoint load time.
    generate_tokens(
        model,
        tokenizer,
        selected_prompt,
        context_length=model_config.context_length,
        max_new_tokens=1,
        device=device,
        greedy=True,
        add_bos=add_bos,
        use_kv_cache=True,
    )
    synchronize(device)
    started = time.perf_counter()
    result = generate_tokens(
        model,
        tokenizer,
        selected_prompt,
        context_length=model_config.context_length,
        max_new_tokens=max_new_tokens,
        device=device,
        greedy=True,
        add_bos=add_bos,
        use_kv_cache=True,
    )
    synchronize(device)
    elapsed = max(time.perf_counter() - started, 1.0e-12)
    payload = asdict(result)
    return {
        "prompt": selected_prompt,
        "requested_new_tokens": max_new_tokens,
        "generated_new_tokens": len(result.new_token_ids),
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(result.new_token_ids) / elapsed,
        "model_forward_calls": result.model_forward_calls,
        "model_input_tokens": result.model_input_tokens,
        "cache_rebuilds": result.cache_rebuilds,
        "cache_evictions": result.cache_evictions,
        "peak_kv_cache_bytes": result.peak_kv_cache_bytes,
        "peak_kv_cache_bytes_per_layer": result.peak_kv_cache_bytes_per_layer,
        "generation_result": payload,
    }


def _comparability(runs: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = runs[0]
    reasons: list[str] = []
    checks = (
        ("data_fingerprint", "data fingerprint"),
        ("tokenizer_fingerprint", "tokenizer fingerprint"),
        ("tokens_seen", "training token budget"),
        ("seed", "seed"),
    )
    for run in runs[1:]:
        for key, label in checks:
            if run.get(key) != baseline.get(key):
                reasons.append(
                    f"{run['name']} has a different {label} from {baseline['name']}"
                )
    for key, label in checks[:2]:
        if baseline.get(key) is None:
            reasons.append(f"{baseline['name']} is missing {label}")
    return {"comparable": not reasons, "reasons": reasons}


def _delta(current: float | int, baseline: float | int) -> dict[str, float]:
    absolute = float(current) - float(baseline)
    relative_percent = (
        absolute / abs(float(baseline)) * 100.0 if float(baseline) != 0 else 0.0
    )
    return {"absolute": absolute, "relative_percent": relative_percent}


def _metric_deltas(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    baseline = runs[0]
    paths = {
        "parameters": ("parameters", "total"),
        "train_loss": ("metrics", "train_loss"),
        "validation_loss": ("metrics", "validation_loss"),
        "training_tokens_per_second": ("metrics", "training_tokens_per_second"),
        "wall_clock_seconds": ("metrics", "wall_clock_seconds"),
        "generation_tokens_per_second": ("generation", "tokens_per_second"),
        "model_input_tokens": ("generation", "model_input_tokens"),
        "peak_kv_cache_bytes": ("generation", "peak_kv_cache_bytes"),
    }
    deltas: list[dict[str, Any]] = []
    for run in runs[1:]:
        metrics: dict[str, Any] = {}
        for label, path in paths.items():
            baseline_value = baseline[path[0]][path[1]]
            current_value = run[path[0]][path[1]]
            metrics[label] = {
                "baseline": baseline_value,
                "current": current_value,
                **_delta(current_value, baseline_value),
            }
        deltas.append(
            {"baseline": baseline["name"], "run": run["name"], "metrics": metrics}
        )
    return deltas


def build_comparison_report(
    run_specs: list[tuple[str, Path]],
    *,
    device_name: str = "cpu",
    prompt: str | None = None,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Load, validate, benchmark, and compare two or more checkpoints."""

    if len(run_specs) < 2:
        raise ValueError("At least two runs are required")
    names = [name for name, _ in run_specs]
    if len(names) != len(set(names)):
        raise ValueError("Run names must be unique")
    runs: list[dict[str, Any]] = []
    for name, checkpoint_path in run_specs:
        run = checkpoint_run_record(name, checkpoint_path)
        run["generation"] = _benchmark_generation(
            checkpoint_path,
            device_name=device_name,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        runs.append(run)
    comparability = _comparability(runs)
    warnings = [
        "Validation-loss evidence is based on one seed and is statistically limited."
    ]
    if not comparability["comparable"]:
        warnings.append("Loss deltas are descriptive because run identities differ.")
    return {
        "format_version": COMPARISON_FORMAT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs": runs,
        "comparability": comparability,
        "metric_deltas": _metric_deltas(runs),
        "warnings": warnings,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact, reviewable summary of a comparison report."""

    lines = [
        "# TinyLLM run comparison",
        "",
        f"Comparable: **{str(report['comparability']['comparable']).lower()}**",
        "",
        "| Run | Parameters | Val loss | Train tok/s | Gen tok/s | "
        "KV bytes | Rebuilds | Evictions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        metrics = run["metrics"]
        generation = run["generation"]
        lines.append(
            "| {name} | {parameters} | {validation_loss:.6f} | "
            "{train_tps:.2f} | {generation_tps:.2f} | {cache_bytes} | "
            "{rebuilds} | {evictions} |".format(
                name=run["name"],
                parameters=run["parameters"]["total"],
                validation_loss=metrics["validation_loss"],
                train_tps=metrics["training_tokens_per_second"],
                generation_tps=generation["tokens_per_second"],
                cache_bytes=generation["peak_kv_cache_bytes"],
                rebuilds=generation["cache_rebuilds"],
                evictions=generation["cache_evictions"],
            )
        )
    reasons = report["comparability"]["reasons"]
    if reasons:
        lines.extend(["", "## Comparability reasons", ""])
        lines.extend(f"- {reason}" for reason in reasons)
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def write_comparison_report(
    report: dict[str, Any], output: str | Path, markdown: str | Path | None = None
) -> None:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    if markdown is not None:
        markdown_path = Path(markdown)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(report), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", required=True, metavar="NAME=CHECKPOINT"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown")
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"]
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_specs = parse_run_specifications(args.run)
    report = build_comparison_report(
        run_specs,
        device_name=args.device,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
    )
    write_comparison_report(report, args.output, args.markdown)


if __name__ == "__main__":
    main()
