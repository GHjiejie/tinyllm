# Data directory

`sample.txt` is a small synthetic Chinese corpus written specifically for TinyLLM smoke tests. It is intentionally repetitive so a tiny model can demonstrate a falling loss quickly.

Put local corpora in this directory and reference them from a YAML config. Other files below `data/` are ignored by Git because training text may be large, licensed, or sensitive.

Before training on another corpus, record its source and verify that its license permits the intended use. TinyLLM reads UTF-8 plain text and treats each configured file as one document. When multiple documents are packed into one token stream, an EOS token is inserted between them.

## Larger Chinese experiment

`python scripts/prepare_chinese_corpus.py` downloads [曹雪芹《紅樓夢》, Gutenberg #24264](https://www.gutenberg.org/ebooks/24264) into a local cache and writes `data/hongloumeng.txt`. The source catalog marks this 18th-century text as public domain in the USA; its transcription is credited to Wei-yi Kao. The corpus is kept locally rather than bundled into Git.

Preparation removes the distribution header/footer and separator rules, rejoins hard-wrapped lines, and preserves paragraphs, chapter titles, traditional characters and variant forms. The prepared edition has 868,676 Unicode characters: a 781,808-character training prefix and an 86,868-character validation suffix. `artifacts/corpora/hongloumeng.source.json` records download URL, edition, cleaning policy and SHA-256 hashes. An incomplete download is rejected.

The controlled experiment uses a shared character vocabulary fitted on a reference built only from the two training prefixes; neither validation suffix enters that reference. See the [experiment notes](../docs/experiments/chinese-corpus-comparison.md) for parameter accounting, reproduction and interpretation.
