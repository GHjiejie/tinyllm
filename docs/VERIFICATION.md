# TinyLLM verification record

This document maps the v0.1 baseline in `REQUIREMENTS.md` and the v0.2 scope in `docs/PRD-v0.2.md` to durable implementation and test evidence. Modern architecture experiments in M4 remain outside both completion gates.

## Automated gates

Verified on 2026-08-20 with Python 3.13.11 and PyTorch 2.13.0:

| Gate | Result |
| --- | --- |
| Dependency lock | `uv lock --check` passed |
| Formatting | `ruff format --check .` passed |
| Lint | `ruff check .` passed |
| Unit/integration tests | 59 passed |
| Statement coverage | 87% overall; data cache 91%; checkpoint 95%; TinyGPT 92%; Byte-BPE 91% |
| Package build | v0.2.0 source distribution and wheel built successfully |
| Console entry points | Tokenizer, prepare-data, train, evaluate, and generate help commands passed |
| Diff integrity | `git diff --check` passed |

## v0.2 requirement traceability

| Requirement | Implementation evidence | Verification evidence |
| --- | --- | --- |
| V02-DAT-001 | Canonical source, versioned split/pipeline/EOS policy, tokenizer hashing, and post-encode source recheck in `data_cache.py` | Content, path-independence, tokenizer-invalidation, and source-mutation tests |
| V02-CACHE-001 | Fingerprint directory and manifest schema in `data_cache.py` | Cache-build and manifest test; real CLI smoke run |
| V02-CACHE-002 | Compact little-endian dtype selection, read-only memmap, sampled-window conversion | Dtype-boundary and mmap-batch tests |
| V02-CACHE-003 | Same-directory temporary files, atomic replace, manifest-last commit, SHA-256/range validation, and per-fingerprint build lock | Truncated and equal-size corruption, invalid-ID, snapshot-mutation, and concurrent-builder tests |
| V02-CACHE-004 | `DataConfig` cache fields and `tinyllm-prepare-data` entry point | Config compatibility tests and two-pass CLI smoke run |
| V02-RES-001 | Checkpoint format v2, `data_fingerprint`, `resume_signature`, `resume_environment`, and required batch RNG state | Checkpoint round-trip, environment mismatch, missing/corrupt RNG, and exact-resume tests |
| V02-RES-002 | Ordered pre-state-load validation in `train_experiment` | Config, data, environment, and RNG rejection tests |
| V02-RES-003 | Full RNG restoration plus controlled `stop_after_step` interruption | Independent-process continuous/interrupted recursive `torch.equal` test |
| V02-RES-004 | Separate `--allow-non-exact-resume` and `--allow-legacy-resume` paths | Signature override, data rejection, target-step rejection, and explicit legacy authorization/logging tests |
| V02-KV-001 | Past K/V validation, concatenation, and offset causal mask in `attention.py` | Prefill, decode, shape, and invalid-cache tests |
| V02-KV-002 | Layer-wise `PastKeyValues` and absolute position offsets in `gpt.py` | Ordinary-forward and cached-forward parity tests |
| V02-KV-003 | Capability-driven prefill, single-token decode, and full-window rebuild in `generate.py` | Greedy and seeded top-k/top-p parity, work reduction, and rebuild tests |
| V02-KV-004 | Requested/used/fallback generation statistics and `--no-kv-cache` | Cached/reference integration, zero-token semantics, fallback, and real work comparison |

## v0.2 acceptance-test traceability

| Acceptance item | Test evidence |
| --- | --- |
| V02-TST-001 Cache first build | `test_cache_build_hit_manifest_and_mmap_batches` |
| V02-TST-002 Cache hit | `test_cache_build_hit_manifest_and_mmap_batches` |
| V02-TST-003 Cache invalidation | `test_cache_rebuilds_corruption_and_invalidates_content`, `test_data_identity_ignores_path_but_tracks_tokenizer` |
| V02-TST-004 mmap batch | `test_cache_build_hit_manifest_and_mmap_batches` |
| V02-TST-005 Corruption detection | `test_cache_rebuilds_corruption_and_invalidates_content` |
| V02-TST-006 Strict identity validation | `test_strict_resume_rejects_config_and_data_drift` |
| V02-TST-007 Exact resume | `test_interrupted_training_exactly_matches_continuous_training` |
| V02-TST-008 KV prefill | `test_kv_prefill_matches_regular_forward` |
| V02-TST-009 KV decode | `test_kv_decode_matches_full_prefix_last_logits` |
| V02-TST-010 KV generation | `test_cached_generation_matches_reference_and_processes_fewer_tokens` |
| V02-TST-011 Cache rebuild | `test_cached_generation_rebuilds_full_sliding_window` |
| V02-TST-012 Backward compatibility | Ordinary model tests, Bigram fallback test, v0.1 evaluation/generation integration, and legacy-resume test |
| V02-TST-013 Equal-size corruption detection | `test_cache_rebuilds_same_size_binary_corruption` |
| V02-TST-014 Build snapshot stability | `test_cache_aborts_if_source_changes_during_build` |
| V02-TST-015 Concurrent cache build | `test_concurrent_cache_builders_commit_once` |
| V02-TST-016 Exact-resume state validation | `test_exact_resume_requires_environment_and_batch_rng`, `test_exact_resume_rejects_environment_mismatch`, `test_exact_resume_rejects_corrupt_batch_rng` |
| V02-TST-017 Explicit legacy authorization | `test_legacy_checkpoint_requires_explicit_legacy_resume` |
| V02-TST-018 KV sampling parity | `test_cached_sampling_matches_reference_for_fixed_seed` |
| V02-TST-019 KV usage semantics | `test_zero_token_generation_does_not_claim_cache_usage`, `test_bigram_generation_automatically_uses_reference_path` |

## v0.2 real command-line smoke runs

The public data-preparation command was rerun twice against `configs/char.yaml` after the pipeline-identity and checksum upgrade. A forced preparation returned `cache_hit=false`; the next returned `cache_hit=true` for the same fingerprint `68fbc573...15d9ff8d`. Both reported little-endian `uint16`, 1,244 training tokens, 140 validation tokens, and manifest SHA-256 values for both binary splits.

KV Cache was then exercised with the pre-v0.2 `checkpoints/tiny-gpt-smoke/latest.pt`, proving both weight-format compatibility and inference equivalence. For a two-token prompt and 24 greedy output tokens, cached and reference paths returned identical token IDs:

| Metric | KV Cache | Full-prefix reference |
| --- | ---: | ---: |
| Model forward calls | 24 | 24 |
| Model input tokens | 25 | 324 |
| Cache rebuilds | 0 | 0 |

This prompt stayed below the context limit, so KV Cache reduced model input work by 92.3%. Sliding-window rebuild equivalence is covered separately by the automated context-overflow test.

## v0.1 requirement traceability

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

## v0.1 acceptance-test traceability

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

## v0.1 real command-line smoke runs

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
