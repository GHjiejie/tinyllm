# TinyLLM verification record

This document maps the stable-version requirements in `REQUIREMENTS.md` to durable implementation and test evidence. Modern architecture experiments in M4 are intentionally post-stable extensions and are not part of the v0.1 completion gate.

## Automated gates

Verified on 2026-08-20 with Python 3.13.11 and PyTorch 2.13.0:

| Gate | Result |
| --- | --- |
| Dependency lock | `uv lock --check` passed |
| Formatting | `ruff format --check .` passed |
| Lint | `ruff check .` passed |
| Unit/integration tests | 32 passed |
| Statement coverage | 86% overall; Attention 91%; TinyGPT 93%; Byte-BPE 91% |
| Package build | Source distribution and wheel built successfully |
| Console entry points | Tokenizer, train, evaluate, and generate help commands passed |

## Requirement traceability

| Requirement | Implementation evidence | Verification evidence |
| --- | --- | --- |
| TOK-001 | `src/tinyllm/tokenizer/base.py` | Tokenizer persistence and round-trip tests |
| TOK-002 | `src/tinyllm/tokenizer/char.py` | `tests/test_tokenizer.py` |
| TOK-003 | `src/tinyllm/tokenizer/byte_bpe.py` | UTF-8, determinism, boundary, special-token, and merge-order tests |
| DAT-001 | `src/tinyllm/config.py`, `src/tinyllm/data.py` | Config and corpus-loading tests; `data/README.md` records data policy |
| DAT-002 | Raw document split in `src/tinyllm/data.py` | Split tests and end-to-end test |
| DAT-003 | `TokenBatcher` shifted slices | Dataset shift test |
| DAT-004 | Seeded random and sequential batch APIs | RNG restore and deterministic-validation tests |
| MOD-001 | `src/tinyllm/model/bigram.py` | Shape, initial-loss, CLI, and end-to-end tests |
| MOD-002 | `src/tinyllm/model/gpt.py` | Shape, overfit, causality, and parameter tests |
| MOD-003 | `src/tinyllm/model/attention.py` | Causal invariance test |
| MOD-004 | `src/tinyllm/model/mlp.py`, `block.py` | TinyGPT forward and one-batch overfit tests |
| MOD-005 | Tied/untied LM head in `gpt.py` | Exact tied and untied parameter-count tests |
| TRN-001 | `language_model_loss` in `train.py` | Initial-loss and overfit tests |
| TRN-002 | AdamW groups, clipping, constant/cosine LR in `train.py` | End-to-end train/resume test |
| TRN-003 | Device-aware loop and deterministic validation in `train.py` | CPU integration and real MPS smoke runs |
| TRN-004 | JSONL train/validation events in `train.py` | Real smoke logs include every required metric |
| TRN-005 | `src/tinyllm/checkpoint.py` | Logit equality, tokenizer mismatch, resume, and seeded-generation tests |
| GEN-001 | `generate_tokens` in `generate.py` | End-to-end generation and real CLI smoke runs |
| GEN-002 | `filter_logits` and `sample_next_token` | Greedy, temperature, top-k, top-p, and seed tests |

## Acceptance-test traceability

| Acceptance item | Test evidence |
| --- | --- |
| TST-001 Character round trip | `test_character_tokenizer_round_trip_and_determinism` |
| TST-002 Byte-BPE round trip | `test_byte_bpe_round_trip_for_multilingual_utf8` |
| TST-003 Dataset shift | `test_batch_shift_and_seeded_sampling` |
| TST-004 Logits shape | `test_bigram_and_gpt_logits_shape` |
| TST-005 Causal invariance | `test_future_tokens_cannot_change_past_logits` |
| TST-006 Initial loss | `test_initial_loss_is_close_to_log_vocab` |
| TST-007 One-batch overfit | `test_tiny_gpt_can_overfit_one_batch` |
| TST-008 Checkpoint equality | `test_checkpoint_round_trip_preserves_logits_and_metadata` |
| TST-009 Sampling constraints | `tests/test_sampling.py` |
| TST-010 Parameter statistics | `test_exact_parameter_count_for_target_model` |

## Real command-line smoke runs

The bundled sample corpus was used to exercise the public commands on Apple MPS, followed by CPU evaluation and generation:

| Pipeline | Evidence |
| --- | --- |
| Character tokenizer | Trained successfully; vocabulary size 406 |
| Bigram | 164,836 parameters; 200 steps; train loss decreased from 6.57 to 5.08 |
| Character TinyGPT | 130,176 parameters; 500 steps; train loss decreased from 6.02 to 0.80; best validation loss 5.27 |
| Byte-BPE tokenizer | Trained to configured vocabulary size 512; reloaded successfully |
| Byte-BPE TinyGPT | 136,960 parameters; 500 steps; train loss decreased from 6.25 to 1.48; best validation loss 4.77 |
| Evaluation and generation | Both tokenizer variants loaded embedded checkpoint state and generated from prompts |

The sample is deliberately tiny and domain sections are split contiguously, so rising validation loss after the best checkpoint is expected overfitting evidence rather than a target-quality result. The repository saves both `best.pt` and `latest.pt` so this behavior remains observable.

The M3 tokenizer comparison used the same corpus, two-layer architecture, batch size, context length, device, and 500-step schedule:

| Metric | Character | Byte-BPE |
| --- | ---: | ---: |
| Vocabulary size | 406 | 512 |
| Training-split sequence length | 1,245 tokens | 1,596 tokens |
| Median post-warmup training throughput | 86,350 tokens/s | 94,575 tokens/s |
| Best validation loss | 5.27 | 4.77 |

This tiny Chinese corpus is too small for a 512-token BPE to compress well, so Byte-BPE produces a longer sequence than the character tokenizer here. That is a useful measured result rather than an assumption that BPE must always shorten text.

The incremental Byte-BPE trainer was also compared merge-for-merge with a simple full-rescan reference on 200 randomized corpora; every merge list matched.
