# Data directory

`sample.txt` is a small synthetic Chinese corpus written specifically for TinyLLM smoke tests. It is intentionally repetitive so a tiny model can demonstrate a falling loss quickly.

Put local corpora in this directory and reference them from a YAML config. Other files below `data/` are ignored by Git because training text may be large, licensed, or sensitive.

Before training on another corpus, record its source and verify that its license permits the intended use. TinyLLM reads UTF-8 plain text and treats each configured file as one document. When multiple documents are packed into one token stream, an EOS token is inserted between them.
