# TinyLLM

TinyLLM is a small, readable decoder-only language model implemented from scratch with Python and PyTorch. It is designed to make the complete path from UTF-8 text to generated tokens observable and testable.

The project deliberately implements its own character tokenizer, byte-level BPE trainer, shifted-token dataset, causal multi-head attention, GPT blocks, training loop, checkpoint format, and sampling code. It does not use Hugging Face Transformers, Hugging Face Tokenizers, `torch.nn.Transformer`, or fused attention for the core learning path.

The v0.1 baseline is defined in [REQUIREMENTS.md](REQUIREMENTS.md), the v0.2 caching and exact-resume scope in [docs/PRD-v0.2.md](docs/PRD-v0.2.md), and the implemented v0.3 modern-architecture scope in [docs/PRD-v0.3.md](docs/PRD-v0.3.md). Later work is indexed in [docs/PRODUCT_ROADMAP.md](docs/PRODUCT_ROADMAP.md). A minimal single-turn, full-parameter SFT workflow from v0.7 is implemented; the remaining v0.4-v0.8 proposals describe planned work. The detailed component and runtime architecture is documented in [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md), while the layered, diagram-first feature design library starts at [docs/design-concepts/README.md](docs/design-concepts/README.md). The implementation-to-test evidence map and recorded smoke results are in [docs/VERIFICATION.md](docs/VERIFICATION.md).

## What is included

- Deterministic character and Byte-level BPE tokenizers.
- Leakage-safe raw-text train/validation splitting.
- Content-addressed compact token caches backed by read-only NumPy mmap.
- Reproducible random training batches and deterministic validation batches.
- Bigram baseline and pre-norm TinyGPT with independently configurable classic or modern components.
- LayerNorm/RMSNorm, learned positions/RoPE, GELU/SwiGLU, and MHA/GQA/MQA.
- AdamW, optional warmup/cosine decay, gradient clipping, JSONL metrics, and validation.
- Checkpoint v2 with model, optimizer, tokenizer, data identity, optimization signature, runtime identity, and RNG state.
- Strict CPU resume tests proving interrupted and continuous training are bitwise identical.
- TinyGPT KV Cache prefill, learned-position sliding-window rebuild, and RoPE rolling eviction.
- Greedy, temperature, top-k, and top-p generation.
- Versioned JSON/Markdown experiment comparison with identity and comparability checks.
- Minimal single-turn full SFT with assistant/EOS-only loss and complete base-versus-SFT answer reports.
- Optional per-answer loss weighting and frozen independent QA tests with checkpoint ancestry and overlap audits.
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
uv run python -m tinyllm.prepare_data --config configs/char.yaml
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

To increase model capacity on the same sample, use the four-layer, 256-wide character profile. With the sample's 406-token vocabulary it has 3,279,872 parameters, about 25.2 times the two-layer smoke model. The tiny corpus is intended to expose learning and overfitting, so more parameters do not imply better held-out quality.

```bash
uv run python -m tinyllm.tokenizer.train --config configs/tiny-gpt-medium-smoke.yaml
uv run python -m tinyllm.train --config configs/tiny-gpt-medium-smoke.yaml
uv run python -m tinyllm.generate \
  --checkpoint checkpoints/tiny-gpt-medium-smoke/latest.pt \
  --prompt "研究员" \
  --max-new-tokens 80 \
  --top-p 0.95
```

TinyGPT declares KV Cache capability and uses it by default. Add `--no-kv-cache` to run the full-prefix reference path against the same checkpoint. Bigram automatically uses its original reference path. Generation results distinguish whether caching was requested, actually used, or rejected by a model capability fallback.

Train the all-modern smoke profile and inspect structured generation statistics:

```bash
uv run python -m tinyllm.tokenizer.train \
  --config configs/tiny-gpt-classic-v0.3-smoke.yaml
uv run python -m tinyllm.train \
  --config configs/tiny-gpt-classic-v0.3-smoke.yaml
uv run python -m tinyllm.train --config configs/tiny-gpt-modern-smoke.yaml
uv run python -m tinyllm.generate \
  --checkpoint checkpoints/tiny-gpt-modern-smoke/latest.pt \
  --prompt "研究员" \
  --max-new-tokens 100 \
  --json
```

Compare classic and modern runs trained with the same data and Token budget:

```bash
uv run python -m tinyllm.compare \
  --run classic=checkpoints/tiny-gpt-classic-v0.3-smoke/latest.pt \
  --run modern=checkpoints/tiny-gpt-modern-smoke/latest.pt \
  --output artifacts/comparisons/classic-vs-modern.json \
  --markdown artifacts/comparisons/classic-vs-modern.md
```

Train and inspect Byte-level BPE independently:

```bash
uv run python -m tinyllm.tokenizer.train --config configs/byte-bpe.yaml
```

`configs/tiny-gpt.yaml` contains the target four-layer, 256-wide architecture. With a full 4096-token vocabulary and tied embeddings it has approximately 4.27 million parameters. Change `data.train_files` to a licensed local corpus and train the 4096-token Byte-BPE tokenizer before starting that experiment.

## Resume an interrupted run

Checkpoint v2 binds the model to its tokenizer, source-data fingerprint, optimization settings, resolved runtime environment, and private batch-sampler RNG state. With an unchanged config and matching runtime, resume is strict and exact by default:

```bash
uv run python -m tinyllm.train \
  --config configs/tiny-gpt-smoke.yaml \
  --resume checkpoints/tiny-gpt-smoke/latest.pt
```

Changing an optimization-trajectory setting such as `training.max_steps` or the learning rate is intentionally rejected. To continue with such a change, opt into a non-exact continuation:

```bash
uv run python -m tinyllm.train \
  --config configs/tiny-gpt-smoke.yaml \
  --resume checkpoints/tiny-gpt-smoke/latest.pt \
  --allow-non-exact-resume
```

This flag does not bypass model, tokenizer, or data-fingerprint checks. A v0.1 checkpoint has no data fingerprint and therefore uses a separate, visibly weaker legacy path:

```bash
uv run python -m tinyllm.train \
  --config configs/tiny-gpt-smoke.yaml \
  --resume checkpoints/v0.1/latest.pt \
  --allow-legacy-resume
```

Legacy continuation records `exact_resume=false` and `data_identity_verified=false`. v0.1 checkpoints remain usable for evaluation and generation without this training-only flag.

## Configuration

Every command uses one YAML experiment file. Unknown fields are rejected to catch misspelled settings. The tokenizer's actual vocabulary size is injected into the model and checked on resume, so a mismatch cannot silently corrupt token IDs.

Token caching is enabled by default and can be configured per experiment:

```yaml
data:
  cache_enabled: true
  cache_dir: artifacts/token-cache
```

The cache key covers corpus contents, the versioned split algorithm, encoding/cleaning/EOS policy, data-pipeline version, and complete tokenizer state. The first preparation writes compact little-endian token files plus SHA-256 metadata; later runs validate checksums, compact dtype, and token ranges before using read-only memory maps. Builders for one fingerprint are serialized on the local host, and corpus identity is checked again after encoding to prevent a changed source from being committed under a stale key. Set `cache_enabled: false` to use the in-memory path while retaining the same snapshot-identity check for resume validation.

The bundled configs serve different purposes:

| Config | Purpose |
| --- | --- |
| `configs/char.yaml` | Train the character tokenizer |
| `configs/byte-bpe.yaml` | Train a 512-token Byte-BPE tokenizer on the sample |
| `configs/bigram.yaml` | Validate the full pipeline with the Bigram baseline |
| `configs/tiny-gpt-smoke.yaml` | Train a fast two-layer character TinyGPT |
| `configs/tiny-gpt-medium-smoke.yaml` | Train a four-layer, 256-wide character TinyGPT with approximately 3.28M parameters on the sample |
| `configs/tiny-gpt.yaml` | Target approximately 4M-parameter Byte-BPE experiment |
| `configs/tiny-gpt-classic-v0.3-smoke.yaml` | CPU classic baseline for v0.3 comparison |
| `configs/tiny-gpt-modern-smoke.yaml` | CPU-scale RMSNorm/RoPE/SwiGLU/GQA smoke experiment |
| `configs/tiny-gpt-modern.yaml` | Parameter-near modern Byte-BPE experiment |

Training writes raw JSONL events containing loss, perplexity, learning rate, gradient norm, tokens per second, tokens seen, and available device memory. Local corpora, logs, tokenizers, and checkpoints are ignored by Git.

## React training dashboard

The local [training dashboard](web/README.md) connects to a real PyTorch backend: edit model and training settings, start or stop a run, follow live metric curves and validation-time text previews, and generate from saved checkpoints. It also retains the recorded 130K- and 3.28M-parameter experiments for comparison.

The default lifecycle view follows the recorded Chinese corpus through splitting, pretraining, three SFT iterations, development validation, checkpoint selection, a frozen 120-question independent test, and error analysis. It shows actual datasets, model ancestry, separate loss objectives, best-versus-latest checkpoints, searchable answer comparisons, and local single-turn inference. The lifecycle API refreshes local records; an explicitly labeled snapshot supports browsing without weights. Export that snapshot with `.venv/bin/python scripts/export_lifecycle.py`. SFT training remains a CLI workflow; the page visualizes its recorded results.

The **Token and model internals** view traces a real CPU forward pass: Unicode characters, vocabulary IDs, exact embedding rows and learned positions, every Transformer block's normalization/QKV/causal attention/FFN/residual vectors, and full-vocabulary next-token probabilities. Select an input position, layer, attention head or vector dimension to inspect actual checkpoint values. Unknown characters remain visible as UNK mappings; a labeled offline example never substitutes for a different input. Export the example with `.venv/bin/python scripts/export_model_trace.py`.

The **Loss, backpropagation and updates** view executes 1–12 real training steps on a temporary checkpoint copy with a fresh AdamW optimizer. Inspect assistant/EOS-only cross-entropy, masked logits gradients, activation gradients through all four Transformer blocks, global gradient clipping, and any parameter row before and after an update. A scalar inspector expands the actual AdamW moments, bias correction, weight decay and adaptive update. History inspection preserves the experiment's latest step and optimizer trajectory; original checkpoint files remain unchanged. Fixed-sample eval loss is distinguished from dropout-enabled training loss and independent validation. Export the labeled default one-step offline recording with `.venv/bin/python scripts/export_training_trace.py`.

The same experiment also records real greedy answers at step 0 and after every update, including each generated Token's original full-vocabulary probability, Top 5 candidates and actual prefix. A separate teacher-forced comparison holds reference prefixes fixed to track comparable answer/EOS probabilities across steps. All response observations run with dropout disabled, preserve the training RNG, and remain browsable locally in the labeled offline recording.

```bash
cd web
npm ci
npm run dev:full
```

After Python dependencies are installed, this starts the local API on port 5181 and the frontend on port 5180. Jobs and checkpoints are saved separately under `artifacts/live-runs/`. For separate terminals, start `.venv/bin/python -m tinyllm.dashboard` at the repository root and `npm run dev` in `web/`. Historical playback remains available; refresh its original snapshot with `python scripts/export_dashboard.py`.

The [larger Chinese corpus experiment](docs/experiments/chinese-corpus-comparison.md) replaces the tiny sample with 868,676 characters from the public-domain *Dream of the Red Chamber*. Two controlled 3.28M-parameter runs share a vocabulary, model and training budget. The page compares their real curves, saved generations and evaluation on the same unseen Chinese text. To reproduce while the dashboard is running:

```bash
.venv/bin/python scripts/prepare_chinese_corpus.py
.venv/bin/python scripts/run_chinese_comparison.py --max-steps 3000 --evaluate
```

## Minimal dialogue fine-tuning

The [short QA experiment](docs/experiments/short-qa-sft.md) reuses the trained Chinese model's exact weights, tokenizer and 64-character context. Its synthetic fixture contains 160 training pairs, 32 held-out phrasings for validation/checkpoint selection, and eight separate boundary probes. The fixed `問：…\n答：…` template uses characters in the existing vocabulary. Only assistant content and the real EOS token contribute to loss; complete examples are right-padded with ignored targets, without packing or silent truncation.

After producing the Chinese base checkpoint above:

```bash
.venv/bin/python scripts/prepare_short_qa.py --check
.venv/bin/python -m tinyllm.sft train \
  --base-checkpoint artifacts/live-runs/run-7b2cf310a73a/checkpoints/latest.pt \
  --train-file data/short-qa/train.jsonl \
  --validation-file data/short-qa/validation.jsonl \
  --output-dir artifacts/sft-short-qa/first-run \
  --max-steps 800 --eval-interval 100
.venv/bin/python -m tinyllm.sft_evaluate compare \
  --base-checkpoint artifacts/live-runs/run-7b2cf310a73a/checkpoints/latest.pt \
  --checkpoint artifacts/sft-short-qa/first-run/checkpoints/best.pt \
  --validation-file data/short-qa/validation.jsonl \
  --probes-file data/short-qa/probes.jsonl \
  --output artifacts/sft-short-qa/first-run/comparison.json \
  --markdown artifacts/sft-short-qa/first-run/comparison.md
.venv/bin/python -m tinyllm.sft_evaluate chat \
  --checkpoint artifacts/sft-short-qa/first-run/checkpoints/best.pt \
  --prompt '你好啊。'
```

Run IDs are local: use the actual Chinese run's checkpoint and tokenizer paths if reproducing the base experiment. Use a new output directory for another SFT run. Fine-tuning resets the optimizer, counters and schedule and saves base/data fingerprints plus best/latest checkpoints separately. It does not use pretraining `--resume`; SFT resume, multi-turn memory and LoRA remain out of scope. Unknown characters and overlong questions are rejected. This small experiment measures short-answer adaptation, not general chat quality.

The [follow-up optimization experiment](docs/experiments/short-qa-optimization.md) adds question-dependent contrast examples, instruction wording coverage, `--loss-weighting example`, and a separate frozen 120-question test. Model selection uses development validation only. `python -m tinyllm.sft_benchmark --help` exposes the independent comparison tool; it verifies every SFT ancestor's training/validation fingerprints, frozen test/answer-rubric hashes, and exact normalized question separation before generating any answers.

Frozen-reference matching increased from 2/120 to 24/120. Some short instructions, antonyms and common facts improved, while arithmetic and relation reasoning remained unreliable. The complete report includes every answer and does not present reference matching as general chat accuracy.

## Tests

Run the complete CPU test suite:

```bash
uv run pytest
```

Run the release coverage gates:

```bash
uv run pytest --cov=tinyllm --cov-report=json:coverage.json --cov-fail-under=87
uv run python scripts/check_coverage.py coverage.json
```

The tests cover tokenizer round trips, dataset shifting, deterministic mmap batches, cache invalidation and corruption recovery, modern-component reference formulas, causal invariance, one-batch overfitting, checkpoint compatibility, exact resume, MHA/GQA/MQA Cache bytes, learned rebuild and RoPE rolling parity, comparison reports, sampling constraints, and exact parameter counting.

## Repository layout

```text
configs/                 Experiment YAML files
data/                    Corpus documentation and a tiny synthetic sample
src/tinyllm/tokenizer/   Character tokenizer and Byte-level BPE
src/tinyllm/model/       Bigram, attention, MLP, blocks, and TinyGPT
src/tinyllm/data.py      Corpus splitting, encoding, and batching
src/tinyllm/data_cache.py Content fingerprints, binary cache, and mmap loading
src/tinyllm/prepare_data.py Explicit token-cache preparation CLI
src/tinyllm/train.py     Optimization, validation, logging, and checkpoint loop
src/tinyllm/evaluate.py  Deterministic validation CLI
src/tinyllm/generate.py  Reference and KV-cached autoregressive sampling CLI
src/tinyllm/experiment.py Experiment identity and metric extraction
src/tinyllm/compare.py   Versioned JSON/Markdown run-comparison CLI
docs/PRD-v0.2.md         v0.2 product requirements and acceptance criteria
docs/PRD-v0.3.md         v0.3 modern architecture requirements and acceptance criteria
docs/PRD-v0.4.md         Proposed single-device training-efficiency requirements
docs/PRD-v0.5.md         Proposed scalable data-pipeline requirements
docs/PRD-v0.6.md         Proposed optimized-Attention backend requirements
docs/PRD-v0.7.md         Proposed SFT and LoRA requirements
docs/PRD-v0.8.md         Proposed HTTP streaming-serving requirements
docs/PRODUCT_ROADMAP.md  Version status, dependencies, and cross-version gates
tests/                   Fast correctness and end-to-end tests
```

## Data responsibility

The included sample is original synthetic text provided under this repository's MIT license. For any other corpus, confirm its source, license, and privacy constraints before training. Do not commit private corpora or generated checkpoints containing sensitive memorized text.
