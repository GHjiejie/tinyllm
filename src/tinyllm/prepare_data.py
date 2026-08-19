"""Prepare or verify a content-addressed mmap token cache."""

from __future__ import annotations

import argparse
import json

from tinyllm.config import load_experiment_config
from tinyllm.data_cache import prepare_token_cache
from tinyllm.tokenizer import load_tokenizer


def prepare_data(config_path: str, *, force: bool = False) -> dict[str, object]:
    """Prepare a configured cache and return user-facing metadata."""

    config = load_experiment_config(config_path)
    if not config.data.cache_enabled:
        raise ValueError("data.cache_enabled must be true for prepare_data")
    tokenizer = load_tokenizer(config.tokenizer.path)
    cache = prepare_token_cache(config.data, tokenizer, force=force)
    manifest = cache.manifest
    build = manifest.get("build", {})
    return {
        "data_fingerprint": manifest["data_fingerprint"],
        "cache_hit": cache.cache_hit,
        "cache_path": str(cache.path),
        "dtype": manifest["dtype"],
        "train_tokens": manifest["splits"]["train"]["tokens"],
        "validation_tokens": manifest["splits"]["validation"]["tokens"],
        "build_mode": build.get("mode", "legacy-v0.2"),
        "chunk_chars": build.get("chunk_chars"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    parser.add_argument("--force", action="store_true", help="Rebuild a valid cache")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = prepare_data(args.config, force=args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
