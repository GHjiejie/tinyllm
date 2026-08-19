from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tinyllm.config import DataConfig
from tinyllm.data import (
    build_batchers,
    encode_documents,
    load_train_validation_documents,
)
from tinyllm.data_cache import (
    build_data_identity,
    prepare_token_cache,
    token_dtype_for_vocab,
)
from tinyllm.tokenizer.byte_bpe import ByteBPETokenizer
from tinyllm.tokenizer.char import CharTokenizer


class TrackingCharTokenizer(CharTokenizer):
    def __init__(self) -> None:
        super().__init__()
        self.encoded_text_lengths: list[int] = []

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        self.encoded_text_lengths.append(len(text))
        return super().encode(text, add_bos=add_bos, add_eos=add_eos)


class FailingCharTokenizer(CharTokenizer):
    def __init__(self, *, fail_on_call: int) -> None:
        super().__init__()
        self.fail_on_call = fail_on_call
        self.encode_calls = 0

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        self.encode_calls += 1
        if self.encode_calls == self.fail_on_call:
            raise RuntimeError("injected streaming encode failure")
        return super().encode(text, add_bos=add_bos, add_eos=add_eos)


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


def _reference_split_ids(
    config: DataConfig, tokenizer: CharTokenizer | ByteBPETokenizer
) -> tuple[list[int], list[int]]:
    training, validation = load_train_validation_documents(config)
    return (
        encode_documents(
            training,
            tokenizer,
            add_eos_between_documents=config.add_eos_between_documents,
        ),
        encode_documents(
            validation,
            tokenizer,
            add_eos_between_documents=config.add_eos_between_documents,
        ),
    )


def test_char_cache_build_streams_bounded_chunks_with_reference_equivalence(
    tmp_path: Path,
) -> None:
    corpus = "天地玄黄\n宇宙洪荒。\r\n" * 50
    corpus_path = tmp_path / "unicode.txt"
    corpus_path.write_text(corpus, encoding="utf-8")
    config = DataConfig(
        train_files=(str(corpus_path),),
        validation_fraction=0.23,
        cache_dir=str(tmp_path / "cache"),
        cache_chunk_chars=17,
    )
    tokenizer = TrackingCharTokenizer()
    tokenizer.train(corpus)
    expected_train, expected_validation = _reference_split_ids(config, tokenizer)
    tokenizer.encoded_text_lengths.clear()

    cache = prepare_token_cache(config, tokenizer)
    assert cache.train_tokens.tolist() == expected_train
    assert cache.validation_tokens.tolist() == expected_validation
    assert cache.manifest["build"] == {
        "mode": "streaming-char",
        "chunk_chars": 17,
    }
    assert tokenizer.encoded_text_lengths
    assert max(tokenizer.encoded_text_lengths) <= config.cache_chunk_chars


def test_whitespace_bpe_streaming_preserves_runs_across_read_boundaries(
    tmp_path: Path,
) -> None:
    corpus = "alphaalphabet beta\t世界世界 gamma\n" * 20
    corpus_path = tmp_path / "bpe.txt"
    corpus_path.write_text(corpus, encoding="utf-8")
    config = DataConfig(
        train_files=(str(corpus_path),),
        validation_fraction=0.19,
        cache_dir=str(tmp_path / "cache"),
        cache_chunk_chars=3,
    )
    tokenizer = ByteBPETokenizer(
        target_vocab_size=300,
        min_frequency=1,
        pretokenization="whitespace",
    )
    tokenizer.train(corpus)
    expected_train, expected_validation = _reference_split_ids(config, tokenizer)

    cache = prepare_token_cache(config, tokenizer)
    assert cache.train_tokens.tolist() == expected_train
    assert cache.validation_tokens.tolist() == expected_validation
    assert cache.manifest["build"]["mode"] == "streaming-lexical-bpe"


def test_bpe_without_pretokenization_uses_exact_document_fallback(
    tmp_path: Path,
) -> None:
    corpus = ("abababab世界" * 30) + "\n"
    corpus_path = tmp_path / "bpe-none.txt"
    corpus_path.write_text(corpus, encoding="utf-8")
    config = DataConfig(
        train_files=(str(corpus_path),),
        validation_fraction=0.2,
        cache_dir=str(tmp_path / "cache"),
        cache_chunk_chars=5,
    )
    tokenizer = ByteBPETokenizer(
        target_vocab_size=290,
        min_frequency=1,
        pretokenization="none",
    )
    tokenizer.train(corpus)
    expected_train, expected_validation = _reference_split_ids(config, tokenizer)

    cache = prepare_token_cache(config, tokenizer)
    assert cache.train_tokens.tolist() == expected_train
    assert cache.validation_tokens.tolist() == expected_validation
    assert cache.manifest["build"]["mode"] == "document-fallback"


def test_chunk_size_does_not_change_identity_or_v02_cache_compatibility(
    tmp_path: Path,
) -> None:
    _, config, tokenizer = _cache_fixture(tmp_path)
    small_chunks = replace(config, cache_chunk_chars=7)
    large_chunks = replace(config, cache_chunk_chars=10_000)
    assert (
        build_data_identity(small_chunks, tokenizer).fingerprint
        == build_data_identity(large_chunks, tokenizer).fingerprint
    )

    first = prepare_token_cache(small_chunks, tokenizer)
    manifest_path = first.path / "manifest.json"
    legacy_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    legacy_manifest.pop("build")
    manifest_path.write_text(
        json.dumps(legacy_manifest, ensure_ascii=False), encoding="utf-8"
    )

    compatible = prepare_token_cache(large_chunks, tokenizer)
    assert compatible.cache_hit is True
    assert compatible.path == first.path


def test_streaming_failure_removes_temporary_files_and_commit_marker(
    tmp_path: Path,
) -> None:
    corpus_path, config, tokenizer = _cache_fixture(tmp_path)
    config = replace(config, cache_chunk_chars=8)
    committed = prepare_token_cache(config, tokenizer)
    assert (committed.path / "manifest.json").is_file()

    failing = FailingCharTokenizer(fail_on_call=2)
    failing.train(corpus_path.read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="injected streaming encode failure"):
        prepare_token_cache(config, failing, force=True)

    assert not (committed.path / "manifest.json").exists()
    assert not list(committed.path.glob(".*.tmp"))


def test_streaming_plan_preserves_multi_document_split_and_empty_filtering(
    tmp_path: Path,
) -> None:
    paths: list[str] = []
    documents = ["alpha\n", "beta\n", "", "gamma\n", "delta\n"]
    for index, document in enumerate(documents):
        path = tmp_path / f"document-{index}.txt"
        path.write_text(document, encoding="utf-8")
        paths.append(str(path))
    config = DataConfig(
        train_files=tuple(paths),
        validation_fraction=0.25,
        cache_dir=str(tmp_path / "cache"),
        cache_chunk_chars=2,
    )
    tokenizer = CharTokenizer()
    tokenizer.train("".join(documents))
    expected_train, expected_validation = _reference_split_ids(config, tokenizer)

    cache = prepare_token_cache(config, tokenizer)
    assert cache.train_tokens.tolist() == expected_train
    assert cache.validation_tokens.tolist() == expected_validation
    assert cache.manifest["documents"] == {"train": 3, "validation": 1}

    no_boundaries = replace(
        config,
        add_eos_between_documents=False,
        cache_dir=str(tmp_path / "no-boundary-cache"),
    )
    with pytest.raises(ValueError, match="requires EOS boundaries"):
        prepare_token_cache(no_boundaries, tokenizer)


def test_streaming_plan_preserves_explicit_validation_documents(
    tmp_path: Path,
) -> None:
    train_paths = []
    for index, document in enumerate(("train one\n", "train two\n")):
        path = tmp_path / f"train-{index}.txt"
        path.write_text(document, encoding="utf-8")
        train_paths.append(str(path))
    validation_path = tmp_path / "validation.txt"
    validation_path.write_text("held out\n", encoding="utf-8")
    config = DataConfig(
        train_files=tuple(train_paths),
        validation_files=(str(validation_path),),
        cache_dir=str(tmp_path / "cache"),
        cache_chunk_chars=3,
    )
    tokenizer = CharTokenizer()
    tokenizer.train("train one\ntrain two\nheld out\n")
    expected_train, expected_validation = _reference_split_ids(config, tokenizer)

    cache = prepare_token_cache(config, tokenizer)
    assert cache.train_tokens.tolist() == expected_train
    assert cache.validation_tokens.tolist() == expected_validation
    assert cache.manifest["documents"] == {"train": 2, "validation": 1}
