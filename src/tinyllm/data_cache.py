"""Content-addressed binary token cache backed by read-only NumPy mmap."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tinyllm.checkpoint import tokenizer_fingerprint
from tinyllm.config import DataConfig
from tinyllm.data import (
    encode_documents,
    load_train_validation_documents,
)
from tinyllm.tokenizer.base import Tokenizer

TOKEN_CACHE_FORMAT_VERSION = 1


class InvalidTokenCacheError(ValueError):
    """Raised internally when a committed cache cannot be trusted."""


@dataclass(frozen=True)
class DataIdentity:
    """Stable fingerprint plus diagnostic source metadata."""

    fingerprint: str
    tokenizer_fingerprint: str
    identity_payload: dict[str, Any]
    train_sources: list[dict[str, Any]]
    validation_sources: list[dict[str, Any]]


@dataclass(frozen=True)
class TokenCache:
    """Loaded token arrays and their verified manifest."""

    train_tokens: np.memmap
    validation_tokens: np.memmap
    manifest: dict[str, Any]
    path: Path
    cache_hit: bool


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Corpus file not found: {path}") from exc
    return digest.hexdigest(), size


def _source_records(paths: tuple[str, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for configured_path in paths:
        path = Path(configured_path)
        digest, size = _sha256_file(path)
        records.append(
            {
                "path": str(path.resolve()),
                "sha256": digest,
                "bytes": size,
            }
        )
    return records


def build_data_identity(config: DataConfig, tokenizer: Tokenizer) -> DataIdentity:
    """Hash corpus contents and every setting that changes produced token IDs."""

    train_sources = _source_records(config.train_files)
    validation_sources = _source_records(config.validation_files)
    tokenizer_hash = tokenizer_fingerprint(tokenizer)
    identity_payload = {
        "format_version": TOKEN_CACHE_FORMAT_VERSION,
        "train_sources": [
            {"sha256": source["sha256"], "bytes": source["bytes"]}
            for source in train_sources
        ],
        "validation_sources": [
            {"sha256": source["sha256"], "bytes": source["bytes"]}
            for source in validation_sources
        ],
        "validation_fraction": (
            None if validation_sources else config.validation_fraction
        ),
        "encoding": config.encoding,
        "cleaning": config.cleaning,
        "add_eos_between_documents": config.add_eos_between_documents,
        "tokenizer_fingerprint": tokenizer_hash,
    }
    canonical = json.dumps(
        identity_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    fingerprint = hashlib.sha256(canonical).hexdigest()
    return DataIdentity(
        fingerprint=fingerprint,
        tokenizer_fingerprint=tokenizer_hash,
        identity_payload=identity_payload,
        train_sources=train_sources,
        validation_sources=validation_sources,
    )


def token_dtype_for_vocab(vocab_size: int) -> np.dtype[Any]:
    """Choose the smallest little-endian unsigned dtype that fits token IDs."""

    if vocab_size <= 2**16:
        return np.dtype("<u2")
    if vocab_size <= 2**32:
        return np.dtype("<u4")
    return np.dtype("<u8")


def _atomic_write_tokens(
    destination: Path, token_ids: list[int], dtype: np.dtype[Any]
) -> int:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.asarray(token_ids, dtype=dtype).tofile(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination.stat().st_size


def _atomic_write_manifest(destination: Path, manifest: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _load_cache(cache_path: Path, identity: DataIdentity) -> TokenCache:
    manifest_path = cache_path / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise InvalidTokenCacheError(
            "Token cache manifest is missing or invalid"
        ) from exc
    if not isinstance(manifest, dict):
        raise InvalidTokenCacheError("Token cache manifest must be a JSON object")
    if manifest.get("format_version") != TOKEN_CACHE_FORMAT_VERSION:
        raise InvalidTokenCacheError("Unsupported token cache format")
    if manifest.get("data_fingerprint") != identity.fingerprint:
        raise InvalidTokenCacheError("Token cache fingerprint mismatch")
    try:
        dtype = np.dtype(manifest["dtype"])
    except (KeyError, TypeError) as exc:
        raise InvalidTokenCacheError("Token cache dtype is invalid") from exc
    if dtype not in {np.dtype("<u2"), np.dtype("<u4"), np.dtype("<u8")}:
        raise InvalidTokenCacheError("Token cache dtype is unsupported")

    arrays: dict[str, np.memmap] = {}
    for split in ("train", "validation"):
        try:
            split_metadata = manifest["splits"][split]
            token_count = int(split_metadata["tokens"])
            expected_bytes = int(split_metadata["bytes"])
            filename = str(split_metadata["file"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidTokenCacheError(
                f"Token cache {split} metadata is invalid"
            ) from exc
        if token_count <= 0 or expected_bytes != token_count * dtype.itemsize:
            raise InvalidTokenCacheError(
                f"Token cache {split} size metadata is invalid"
            )
        binary_path = cache_path / filename
        try:
            actual_bytes = binary_path.stat().st_size
        except FileNotFoundError as exc:
            raise InvalidTokenCacheError(
                f"Token cache {split} binary is missing"
            ) from exc
        if actual_bytes != expected_bytes:
            raise InvalidTokenCacheError(
                f"Token cache {split} binary size does not match manifest"
            )
        arrays[split] = np.memmap(
            binary_path, dtype=dtype, mode="r", shape=(token_count,)
        )
    return TokenCache(
        train_tokens=arrays["train"],
        validation_tokens=arrays["validation"],
        manifest=manifest,
        path=cache_path,
        cache_hit=True,
    )


def prepare_token_cache(
    config: DataConfig,
    tokenizer: Tokenizer,
    *,
    identity: DataIdentity | None = None,
    force: bool = False,
) -> TokenCache:
    """Load a valid content-addressed cache or build and atomically commit it."""

    identity = identity or build_data_identity(config, tokenizer)
    cache_path = Path(config.cache_dir) / identity.fingerprint
    cache_path.mkdir(parents=True, exist_ok=True)
    if not force:
        try:
            return _load_cache(cache_path, identity)
        except InvalidTokenCacheError:
            pass

    training_documents, validation_documents = load_train_validation_documents(config)
    train_ids = encode_documents(
        training_documents,
        tokenizer,
        add_eos_between_documents=config.add_eos_between_documents,
    )
    validation_ids = encode_documents(
        validation_documents,
        tokenizer,
        add_eos_between_documents=config.add_eos_between_documents,
    )
    dtype = token_dtype_for_vocab(tokenizer.vocab_size)
    train_path = cache_path / "train.bin"
    validation_path = cache_path / "validation.bin"
    train_bytes = _atomic_write_tokens(train_path, train_ids, dtype)
    validation_bytes = _atomic_write_tokens(validation_path, validation_ids, dtype)
    manifest = {
        "format_version": TOKEN_CACHE_FORMAT_VERSION,
        "data_fingerprint": identity.fingerprint,
        "tokenizer_fingerprint": identity.tokenizer_fingerprint,
        "identity": identity.identity_payload,
        "sources": {
            "train": identity.train_sources,
            "validation": identity.validation_sources,
        },
        "data_config": {
            "validation_fraction": (
                None if config.validation_files else config.validation_fraction
            ),
            "encoding": config.encoding,
            "cleaning": config.cleaning,
            "add_eos_between_documents": config.add_eos_between_documents,
        },
        "dtype": dtype.str,
        "documents": {
            "train": len(training_documents),
            "validation": len(validation_documents),
        },
        "splits": {
            "train": {
                "file": train_path.name,
                "tokens": len(train_ids),
                "bytes": train_bytes,
            },
            "validation": {
                "file": validation_path.name,
                "tokens": len(validation_ids),
                "bytes": validation_bytes,
            },
        },
    }
    _atomic_write_manifest(cache_path / "manifest.json", manifest)
    built = _load_cache(cache_path, identity)
    return TokenCache(
        train_tokens=built.train_tokens,
        validation_tokens=built.validation_tokens,
        manifest=built.manifest,
        path=built.path,
        cache_hit=False,
    )
