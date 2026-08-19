# TinyLLM

TinyLLM is a small, readable decoder-only language model implemented from scratch with Python and PyTorch. It is designed to make the complete path from UTF-8 text to generated tokens observable and testable.

The project deliberately implements its own character tokenizer, byte-level BPE trainer, shifted-token dataset, causal multi-head attention, GPT blocks, training loop, checkpoint format, and sampling code. It does not use Hugging Face Transformers, Hugging Face Tokenizers, `torch.nn.Transformer`, or fused attention for the core learning path.

The authoritative scope and acceptance criteria are in [REQUIREMENTS.md](REQUIREMENTS.md). The implementation-to-test evidence map and recorded smoke results are in [docs/VERIFICATION.md](docs/VERIFICATION.md).

## What is included

- Deterministic character and Byte-level BPE tokenizers.
- Leakage-safe raw-text train/validation splitting.
- Reproducible random training batches and deterministic validation batches.
- Bigram baseline and pre-norm TinyGPT.
- Explicit Q/K/V projection, causal mask, multi-head attention, and GELU MLP.
- AdamW, optional warmup/cosine decay, gradient clipping, JSONL metrics, and validation.
- Portable checkpoints containing model, optimizer, config, tokenizer, RNG, and batch-sampler state.
- Greedy, temperature, top-k, and top-p generation.
- CPU, CUDA, and Apple MPS device selection.

## Setup

Python 3.10 through 3.13 is supported. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
```

The equivalent pip setup is:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Quick start

Train the character tokenizer and Bigram baseline on the bundled synthetic corpus:

```bash
uv run python -m tinyllm.tokenizer.train --config configs/char.yaml
uv run python -m tinyllm.train --config configs/bigram.yaml
uv run python -m tinyllm.evaluate --checkpoint checkpoints/bigram/latest.pt
uv run python -m tinyllm.generate \
  --checkpoint checkpoints/bigram/latest.pt \
  --prompt "模型" \
  --max-new-tokens 80 \
  --temperature 0.8 \
  --top-k 20
```

Replace the Bigram model with a small character-level Transformer:

```bash
uv run python -m tinyllm.train --config configs/tiny-gpt-smoke.yaml
uv run python -m tinyllm.generate \
  --checkpoint checkpoints/tiny-gpt-smoke/best.pt \
  --prompt "研究员" \
  --max-new-tokens 100 \
  --top-p 0.95
```

Train and inspect Byte-level BPE independently:

```bash
uv run python -m tinyllm.tokenizer.train --config configs/byte-bpe.yaml
```

`configs/tiny-gpt.yaml` contains the target four-layer, 256-wide architecture. With a full 4096-token vocabulary and tied embeddings it has approximately 4.27 million parameters. Change `data.train_files` to a licensed local corpus and train the 4096-token Byte-BPE tokenizer before starting that experiment.

## Resume an interrupted run

Checkpoint resume restores optimizer, Python/PyTorch RNG, CUDA RNG when available, and the private training-batch sampler state:

```bash
uv run python -m tinyllm.train \
  --config configs/tiny-gpt-smoke.yaml \
  --resume checkpoints/tiny-gpt-smoke/latest.pt
```

Increase `training.max_steps` in the config before resuming if the previous run already reached its configured limit. Structural model settings and tokenizer state must still match.

## Configuration

Every command uses one YAML experiment file. Unknown fields are rejected to catch misspelled settings. The tokenizer's actual vocabulary size is injected into the model and checked on resume, so a mismatch cannot silently corrupt token IDs.

The bundled configs serve different purposes:

| Config | Purpose |
| --- | --- |
| `configs/char.yaml` | Train the character tokenizer |
| `configs/byte-bpe.yaml` | Train a 512-token Byte-BPE tokenizer on the sample |
| `configs/bigram.yaml` | Validate the full pipeline with the Bigram baseline |
| `configs/tiny-gpt-smoke.yaml` | Train a fast two-layer character TinyGPT |
| `configs/tiny-gpt.yaml` | Target approximately 4M-parameter Byte-BPE experiment |

Training writes raw JSONL events containing loss, perplexity, learning rate, gradient norm, tokens per second, tokens seen, and available device memory. Local corpora, logs, tokenizers, and checkpoints are ignored by Git.

## Tests

Run the complete CPU test suite:

```bash
uv run pytest
```

The tests cover tokenizer round trips, dataset shifting, deterministic batches, logits shape, causal invariance, initial loss, one-batch overfitting, checkpoint equality and resume, all sampling constraints, and exact parameter counting.

## Repository layout

```text
configs/                 Experiment YAML files
data/                    Corpus documentation and a tiny synthetic sample
src/tinyllm/tokenizer/   Character tokenizer and Byte-level BPE
src/tinyllm/model/       Bigram, attention, MLP, blocks, and TinyGPT
src/tinyllm/data.py      Corpus splitting, encoding, and batching
src/tinyllm/train.py     Optimization, validation, logging, and checkpoint loop
src/tinyllm/evaluate.py  Deterministic validation CLI
src/tinyllm/generate.py  Autoregressive sampling CLI
tests/                   Fast correctness and end-to-end tests
```

## Data responsibility

The included sample is original synthetic text provided under this repository's MIT license. For any other corpus, confirm its source, license, and privacy constraints before training. Do not commit private corpora or generated checkpoints containing sensitive memorized text.
