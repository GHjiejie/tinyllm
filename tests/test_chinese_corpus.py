from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_chinese_corpus.py"
SPEC = importlib.util.spec_from_file_location("prepare_chinese_corpus", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(corpus)


def test_incomplete_download_is_rejected() -> None:
    raw = f"license\n{corpus.START}\n第一回\n这是一份中断的下载".encode()
    with pytest.raises(ValueError, match="complete Gutenberg"):
        corpus.clean_book(raw)


def test_cleaning_excludes_license_and_preserves_chinese_paragraphs() -> None:
    raw = (
        f"\ufefflicense\r\n{corpus.START}\r\n\r\n"
        "第一回　故事标题\r\n----------------\r\n"
        "　　這是被排版\r\n折行的句子。\r\n"
        "　　第二個段落。\r\n\r\n"
        f"{corpus.END}\r\nlicense newsletter"
    ).encode()
    assert corpus.clean_book(raw) == (
        "第一回　故事标题\n\n這是被排版折行的句子。\n\n第二個段落。\n"
    )
