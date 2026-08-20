from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from tinyllm.config import DataConfig
from tinyllm.data import build_batchers
from tinyllm.data_cache import (
    SourceDataChangedError,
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
    assert manifest["format_version"] == 2
    assert manifest["identity"]["data_pipeline_version"] == 1
    assert manifest["identity"]["split"]["algorithm_version"] == 1
    assert (
        manifest["identity"]["document_eos_policy"] == "append_eos_after_each_document"
    )
    dtype = np.dtype(manifest["dtype"])
    for split in ("train", "validation"):
        metadata = manifest["splits"][split]
        binary = first.path / metadata["file"]
        assert binary.stat().st_size == metadata["tokens"] * dtype.itemsize
        assert len(metadata["sha256"]) == 64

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


def test_cache_rebuilds_same_size_binary_corruption(tmp_path: Path) -> None:
    _, config, tokenizer = _cache_fixture(tmp_path)
    first = prepare_token_cache(config, tokenizer)
    train_path = first.path / "train.bin"
    original = train_path.read_bytes()
    corrupted = bytearray(original)
    corrupted[len(corrupted) // 2] ^= 0x01
    train_path.write_bytes(corrupted)
    assert train_path.stat().st_size == len(original)

    rebuilt = prepare_token_cache(config, tokenizer)

    assert rebuilt.cache_hit is False
    assert train_path.read_bytes() == original


def test_cache_aborts_if_source_changes_during_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_path, config, tokenizer = _cache_fixture(tmp_path)
    identity = build_data_identity(config, tokenizer)
    import tinyllm.data_cache as data_cache

    original_loader = data_cache.load_train_validation_documents

    def load_then_change(config_to_load: DataConfig) -> tuple[list[str], list[str]]:
        documents = original_loader(config_to_load)
        corpus_path.write_text(
            corpus_path.read_text(encoding="utf-8") + "changed", encoding="utf-8"
        )
        return documents

    monkeypatch.setattr(data_cache, "load_train_validation_documents", load_then_change)

    with pytest.raises(SourceDataChangedError, match="changed"):
        prepare_token_cache(config, tokenizer, identity=identity)
    assert not (
        Path(config.cache_dir) / identity.fingerprint / "manifest.json"
    ).exists()


def test_concurrent_cache_builders_commit_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, config, tokenizer = _cache_fixture(tmp_path)
    import tinyllm.data_cache as data_cache

    original_loader = data_cache.load_train_validation_documents
    build_calls = 0

    def counted_loader(config_to_load: DataConfig) -> tuple[list[str], list[str]]:
        nonlocal build_calls
        build_calls += 1
        return original_loader(config_to_load)

    monkeypatch.setattr(data_cache, "load_train_validation_documents", counted_loader)
    identity = build_data_identity(config, tokenizer)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _: prepare_token_cache(config, tokenizer, identity=identity),
                range(2),
            )
        )

    assert sorted(result.cache_hit for result in results) == [False, True]
    assert build_calls == 1
    assert all(result.manifest == results[0].manifest for result in results)


def test_cache_rejects_out_of_vocabulary_binary_even_with_valid_checksum(
    tmp_path: Path,
) -> None:
    _, config, tokenizer = _cache_fixture(tmp_path)
    first = prepare_token_cache(config, tokenizer)
    manifest_path = first.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path = first.path / "train.bin"
    tokens = np.memmap(train_path, dtype=np.dtype(manifest["dtype"]), mode="r+")
    tokens[0] = tokenizer.vocab_size
    tokens.flush()
    del tokens
    manifest["splits"]["train"]["sha256"] = hashlib.sha256(
        train_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    rebuilt = prepare_token_cache(config, tokenizer)

    assert rebuilt.cache_hit is False
    assert int(rebuilt.train_tokens.max()) < tokenizer.vocab_size


def test_cache_writer_rejects_tokenizer_ids_outside_vocab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, config, tokenizer = _cache_fixture(tmp_path)

    def invalid_encode(_: str, **__: object) -> list[int]:
        return [tokenizer.vocab_size]

    monkeypatch.setattr(tokenizer, "encode", invalid_encode)

    with pytest.raises(ValueError, match="valid vocabulary range"):
        prepare_token_cache(config, tokenizer)


def test_cache_rebuilds_if_binary_disappears_during_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, config, tokenizer = _cache_fixture(tmp_path)
    prepare_token_cache(config, tokenizer)
    import tinyllm.data_cache as data_cache

    original_sha256 = data_cache._sha256_file
    failures_remaining = 2

    def intermittently_missing(path: Path) -> tuple[str, int]:
        nonlocal failures_remaining
        if path.name == "train.bin" and failures_remaining:
            failures_remaining -= 1
            raise FileNotFoundError(path)
        return original_sha256(path)

    monkeypatch.setattr(data_cache, "_sha256_file", intermittently_missing)

    rebuilt = prepare_token_cache(config, tokenizer)

    assert rebuilt.cache_hit is False
    assert failures_remaining == 0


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
