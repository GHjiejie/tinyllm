# TinyLLM verification record

This document maps the v0.1 baseline in `REQUIREMENTS.md`, the v0.2 scope in `docs/PRD-v0.2.md`, and the implemented v0.3 scope in `docs/PRD-v0.3.md` to durable implementation, test, package, and smoke-run evidence.

## Automated gates

Verified on 2026-08-20 with Python 3.13.11 and PyTorch 2.13.0:

| Gate | Result |
| --- | --- |
| Dependency lock | `uv lock --check` passed |
| Formatting | `ruff format --check .` passed |
| Lint | `ruff check .` passed |
| Unit/integration tests | 105 passed |
| Statement coverage | 88.96% overall; compare 96.58%; experiment 98.44%; TinyGPT 96.69%; RMSNorm 100%; RoPE 100% |
| Package build | v0.3.0 source distribution and wheel built successfully |
| Console entry points | Tokenizer, prepare-data, train, evaluate, generate, and compare help commands passed |
| Diff integrity | `git diff --check` passed |

## v0.3 requirement traceability

| Requirement | Implementation evidence | Verification evidence |
| --- | --- | --- |
| V03-CFG | Canonical modern fields and cross-field checks in `config.py`; classic defaults normalize `n_kv_heads` | Orthogonal-combination, invalid-enum/head/base/epsilon, and legacy-payload tests |
| V03-NORM | Float32-statistics `RMSNorm` and shared norm factory in `model/norm.py` | Independent forward/backward formula, scale-direction, no-bias, and integration tests |
| V03-ROPE | Non-persistent frequencies and adjacent-pair rotation in `model/position.py`; explicit `position_offset` in TinyGPT | Position-zero, L2 norm, global-offset segmented decode, invalid-position, and state-dict tests |
| V03-MLP | Configurable GELU/SwiGLU branches with explicit gate/value/down projections in `model/mlp.py` | Reference formula, both-branch gradient, independent-combination, overfit, and parameter tests |
| V03-GQA | Classic combined QKV path plus GQA split projections and non-replicated `[B,H_kv,T,D]` Cache in `attention.py` | MHA reference, MQA/GQA explicit replication, backward, shape, invalid-state, and exact-byte tests |
| V03-KV | learned rebuild and RoPE pre-decode eviction in `generate.py`; long RoPE strict reference uses full-prefix local causal Attention | Greedy/sampling parity beyond context, zero rebuild, positive eviction, single-Token work, bounded bytes, and learned regression tests |
| V03-COMP | Stable classic names/shapes; normalized model comparison before load; effective modern config in v2 signature | Legacy-field state load, existing v0.2 suite, modern CLI checkpoint chain, and config-drift rejection evidence |
| V03-EXP | Portable metric summaries in Checkpoint, canonical config hash, identity extraction, generation benchmark, comparability checks | Same-identity and drift reports, insufficient-metric errors, JSONL fallback, schema and Markdown tests |
| V03-CLI | `--json` generation statistics and `tinyllm-compare` entry point | Real module help checks plus CPU train/evaluate/generate/compare subprocess test |

## v0.3 acceptance-test traceability

| Acceptance item | Test evidence |
| --- | --- |
| V03-TST-001 Classic defaults | `test_classic_state_dict_names_and_default_config_remain_compatible`, existing v0.2 tests |
| V03-TST-002 Config combinations | `test_modern_components_are_independently_configurable`, `test_modern_invalid_configurations_fail_before_forward` |
| V03-TST-003/004 RMSNorm | `test_rmsnorm_forward_matches_float32_reference`, `test_rmsnorm_backward_matches_reference` |
| V03-TST-005/006 RoPE invariants | `test_rope_position_zero_is_identity_and_norm_is_preserved` |
| V03-TST-007 RoPE offset | `test_rope_segmented_cached_forward_matches_full_global_positions` |
| V03-TST-008 SwiGLU | `test_swiglu_forward_and_both_branch_gradients_match_reference` |
| V03-TST-009/010/011 GQA boundaries | `test_mha_boundary_preserves_classic_combined_projection`, parametrized explicit replication and Cache tests |
| V03-TST-012 GQA Cache bytes | `test_gqa_cache_bytes_are_exact_fraction_of_mha` |
| V03-TST-013 Modern forward | `test_modern_forward_is_causal_and_loss_interface_is_unchanged` |
| V03-TST-014 Modern overfit | `test_modern_model_can_overfit_one_fixed_batch` |
| V03-TST-015 Modern Checkpoint | `test_modern_checkpoint_round_trip_preserves_logits` and full modern CLI chain |
| V03-TST-016 Classic v0.2 Checkpoint | classic state-name/default test, legacy suite, and release audit loading weights emitted by committed v0.2 source with bitwise-equal logits |
| V03-TST-017 Learned Cache | `test_learned_positions_keep_safe_full_window_rebuild`, existing learned Cache tests |
| V03-TST-018/019/020 RoPE rolling parity | rolling work, greedy parity, and fixed-seed sampling parity tests |
| V03-TST-021 Cache upper bound | rolling peak-byte equality and per-call input-length test |
| V03-TST-022 Invalid Cache | `test_gqa_rejects_invalid_cache_heads_dtype_and_device`, RoPE position-state validation |
| V03-TST-023 Parameter statistics | tied/untied component parameter test and architecture report tests |
| V03-TST-024 Comparability | `test_compare_marks_identity_differences_as_not_comparable` |
| V03-TST-025 Report schema | `test_compare_report_schema_metrics_and_markdown` |
| V03-TST-026 Modern CLI | `test_modern_train_evaluate_generate_compare_cli_chain` |

## v0.3 real CPU smoke comparison

The committed classic and modern v0.3 smoke configs were run for 50 steps each with the same sample corpus, character Tokenizer, seed 1337, batch size 8, context length 64, and 25,600 training Tokens. The versioned source report is [v0.3-smoke-comparison.json](benchmarks/v0.3-smoke-comparison.json), with a review summary in [v0.3-smoke-comparison.md](benchmarks/v0.3-smoke-comparison.md).

| Metric | Classic | Modern |
| --- | ---: | ---: |
| Parameters | 130,176 | 124,608 |
| Final logged train loss | 5.0381 | 4.9584 |
| Validation loss | 5.6376 | 5.6236 |
| Final logged training Tokens/s | 121,685 | 59,747 |
| Greedy generation Tokens/s | 4,174 | 3,311 |
| Generation model-input Tokens | 2,176 | 97 |
| Cache rebuilds | 33 | 0 |
| Cache evictions | 0 | 33 |
| Peak KV Cache bytes | 65,536 | 32,768 |

The comparator marked the runs `comparable=true`. GQA used exactly 50% of the MHA Cache bytes, and RoPE rolling reduced model-input work by 95.5% in the 96-Token long-generation smoke. Modern training and generation throughput were lower in this short CPU run; the result is retained rather than hidden. The single-seed warning in the report means the small loss difference is mechanism evidence, not a general quality claim.

For the final compatibility audit, the committed v0.2 source tree was exported to a temporary directory, used to initialize a classic TinyGPT and emit its `state_dict` plus reference logits, then loaded by v0.3 with `strict=True`. Parameter loading succeeded and the v0.3 logits were bitwise equal (`atol=rtol=0`).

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
