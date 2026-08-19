from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tinyllm.config import DataConfig
from tinyllm.data import build_batchers
from tinyllm.data_cache import (
    build_data_identity,
    prepare_token_cache,
    token_dtype_for_vocab,
)
from tinyllm.tokenizer.char import CharTokenizer


def _cache_fixture(tmp_path: Path) -> tuple[Path, DataConfig, CharTokenizer]:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text("abcd efgh\n" * 40, encoding="utf-8")
    config = DataConfig(
        train_files=(str(corpus_path),),
        validation_fraction=0.2,
        cache_enabled=True,
        cache_dir=str(tmp_path / "cache"),
    )
    tokenizer = CharTokenizer()
    tokenizer.train("abcd efgh\n")
    return corpus_path, config, tokenizer


def test_token_dtype_uses_smallest_unsigned_storage() -> None:
    assert token_dtype_for_vocab(65_536) == np.dtype("<u2")
    assert token_dtype_for_vocab(65_537) == np.dtype("<u4")
    assert token_dtype_for_vocab(2**32) == np.dtype("<u4")
    assert token_dtype_for_vocab(2**32 + 1) == np.dtype("<u8")


def test_cache_build_hit_manifest_and_mmap_batches(tmp_path: Path) -> None:
    _, config, tokenizer = _cache_fixture(tmp_path)
    first = prepare_token_cache(config, tokenizer)
    assert first.cache_hit is False
    assert first.train_tokens.flags.writeable is False
    assert first.validation_tokens.flags.writeable is False
    assert (first.path / "manifest.json").is_file()
    assert (first.path / "train.bin").is_file()
    assert (first.path / "validation.bin").is_file()

    manifest = json.loads((first.path / "manifest.json").read_text(encoding="utf-8"))
    dtype = np.dtype(manifest["dtype"])
    for split in ("train", "validation"):
        metadata = manifest["splits"][split]
        binary = first.path / metadata["file"]
        assert binary.stat().st_size == metadata["tokens"] * dtype.itemsize

    second = prepare_token_cache(config, tokenizer)
    assert second.cache_hit is True
    assert second.path == first.path
    assert isinstance(second.train_tokens, np.memmap)

    train_batcher, validation_batcher, stats = build_batchers(
        config, tokenizer, context_length=8, seed=11
    )
    assert train_batcher.is_memory_mapped
    assert validation_batcher.is_memory_mapped
    assert stats["cache_hit"] is True
    x, y = train_batcher.sample(4)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_cache_rebuilds_corruption_and_invalidates_content(tmp_path: Path) -> None:
    corpus_path, config, tokenizer = _cache_fixture(tmp_path)
    first = prepare_token_cache(config, tokenizer)
    train_path = first.path / "train.bin"
    train_path.write_bytes(b"broken")

    rebuilt = prepare_token_cache(config, tokenizer)
    assert rebuilt.cache_hit is False
    expected_bytes = rebuilt.manifest["splits"]["train"]["bytes"]
    assert train_path.stat().st_size == expected_bytes

    old_fingerprint = rebuilt.manifest["data_fingerprint"]
    corpus_path.write_text("abcd efgh\n" * 40 + "a", encoding="utf-8")
    changed = prepare_token_cache(config, tokenizer)
    assert changed.cache_hit is False
    assert changed.manifest["data_fingerprint"] != old_fingerprint
    assert changed.path != rebuilt.path


def test_data_identity_ignores_path_but_tracks_tokenizer(tmp_path: Path) -> None:
    corpus_path, config, tokenizer = _cache_fixture(tmp_path)
    moved_path = tmp_path / "moved.txt"
    moved_path.write_bytes(corpus_path.read_bytes())
    moved_config = DataConfig(
        train_files=(str(moved_path),),
        validation_fraction=config.validation_fraction,
        cache_enabled=True,
        cache_dir=config.cache_dir,
    )
    original = build_data_identity(config, tokenizer)
    moved = build_data_identity(moved_config, tokenizer)
    assert moved.fingerprint == original.fingerprint

    changed_tokenizer = CharTokenizer()
    changed_tokenizer.train("abcd efgh\n新")
    changed = build_data_identity(config, changed_tokenizer)
    assert changed.fingerprint != original.fingerprint
