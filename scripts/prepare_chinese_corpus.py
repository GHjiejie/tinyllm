"""Download and prepare the public-domain Chinese novel used by the dashboard."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK_URL = "https://www.gutenberg.org/ebooks/24264"
TEXT_URL = "https://www.gutenberg.org/cache/epub/24264/pg24264.txt"
START = "*** START OF THE PROJECT GUTENBERG EBOOK 紅樓夢 ***"
END = "*** END OF THE PROJECT GUTENBERG EBOOK 紅樓夢 ***"


def clean_book(raw: bytes) -> str:
    """Remove distribution boilerplate and join the edition's hard-wrapped lines."""
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError("Expected a complete Gutenberg #24264 edition")
    body = text.split(START, 1)[1].split(END, 1)[0]
    paragraphs: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            paragraphs.append("".join(current))
            current.clear()

    for line in body.splitlines():
        if re.fullmatch(r"-{5,}", line.strip()):
            continue
        if not line.strip():
            flush()
            continue
        if line.startswith("\u3000") or re.match(
            r"^第[一二三四五六七八九十百]+回", line
        ):
            flush()
        current.append(line.strip())
    flush()
    return "\n\n".join(paragraphs) + "\n"


def prepare(source_file: Path | None = None) -> dict:
    directory = ROOT / "artifacts" / "corpora"
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = source_file or directory / "pg24264.raw.txt"
    if not raw_path.exists():
        request = urllib.request.Request(
            TEXT_URL, headers={"User-Agent": "TinyLLM-local-experiment/0.3"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            raw = response.read()
        raw_path.write_bytes(raw)
    raw = raw_path.read_bytes()
    text = clean_book(raw)
    if len(text) < 500_000:
        raise ValueError("The Chinese corpus is unexpectedly short")
    destination = ROOT / "data" / "hongloumeng.txt"
    destination.write_text(text, encoding="utf-8")
    split = int(len(text) * 0.9)
    metadata = {
        "title": "紅樓夢",
        "author": "曹雪芹（来源版本署名）",
        "source": BOOK_URL,
        "download": TEXT_URL,
        "rights": (
            "Project Gutenberg catalog: Public domain in the USA; "
            "18th-century original text."
        ),
        "edition": (
            "Gutenberg #24264; updated 2021-12-22; transcription credited to Wei-yi Kao"
        ),
        "language": "中文；保留来源版本繁体及异体字，不做简繁转换",
        "cleaning": (
            "Remove Gutenberg header/footer and separator rules; "
            "join hard-wrapped lines; preserve paragraphs and chapter headings."
        ),
        "rawSha256": hashlib.sha256(raw).hexdigest(),
        "textSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "characters": len(text),
        "trainCharacters": split,
        "validationCharacters": len(text) - split,
        "output": str(destination.relative_to(ROOT)),
    }
    (directory / "hongloumeng.source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-file", type=Path, help="An already downloaded complete edition"
    )
    print(
        json.dumps(
            prepare(parser.parse_args().source_file), ensure_ascii=False, indent=2
        )
    )
