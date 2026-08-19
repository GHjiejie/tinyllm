from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tinyllm.prepare_data import prepare_data
from tinyllm.tokenizer.char import CharTokenizer


def _write_config(tmp_path: Path, *, cache_enabled: bool = True) -> Path:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcd efgh\n" * 20, encoding="utf-8")
    tokenizer = CharTokenizer()
    tokenizer.train(corpus.read_text(encoding="utf-8"))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    payload = {
        "name": "prepare-data",
        "data": {
            "train_files": [str(corpus)],
            "validation_fraction": 0.2,
            "cache_enabled": cache_enabled,
            "cache_dir": str(tmp_path / "cache"),
            "cache_chunk_chars": 11,
        },
        "tokenizer": {"type": "char", "path": str(tokenizer_path)},
        "model": {"type": "bigram", "context_length": 4},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8"
    )
    return config_path


def test_prepare_data_reports_streaming_build_and_cache_hit(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    first = prepare_data(str(config_path))
    second = prepare_data(str(config_path))
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert first["data_fingerprint"] == second["data_fingerprint"]
    assert first["build_mode"] == second["build_mode"] == "streaming-char"
    assert first["chunk_chars"] == second["chunk_chars"] == 11


def test_prepare_data_rejects_disabled_cache(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, cache_enabled=False)
    with pytest.raises(ValueError, match="cache_enabled must be true"):
        prepare_data(str(config_path))
