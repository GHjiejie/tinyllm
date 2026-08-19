# TinyLLM verification record

This document maps the v0.1 baseline in `REQUIREMENTS.md` plus the v0.2 and v0.3 scopes in `docs/PRD-v0.2.md` and `docs/PRD-v0.3.md` to durable implementation and test evidence. Modern architecture experiments in M4 remain outside these completion gates.

## Automated gates

Verified on 2026-08-20 with Python 3.13.11 and PyTorch 2.13.0:

| Gate | Result |
| --- | --- |
| Dependency lock | `uv lock --check` passed |
| Formatting | `ruff format --check .` passed |
| Lint | `ruff check .` passed |
| Unit/integration tests | 65 passed |
| Statement coverage | 87% overall; data cache 91%; TinyGPT 91%; Byte-BPE 91% |
| Package build | v0.3.0 source distribution and wheel built successfully |
| Console entry points | Tokenizer, prepare-data, train, evaluate, and generate help commands passed |
| Diff integrity | `git diff --check` passed |

## v0.3 requirement traceability

| Requirement | Implementation evidence | Verification evidence |
| --- | --- | --- |
| V03-KV-001 | `StaticLayerKVCache`, `StaticKVCache`, and `TinyGPT.allocate_kv_cache` | Shape, capacity, dtype, device, length, and byte-count tests |
| V03-KV-002 | Static Attention slices use `copy_` and active prefix views | Stable `data_ptr`, explicit no-`torch.cat` test, parity, and profiler comparison |
| V03-KV-003 | Shared committed length plus storage-preserving `reset()` | Overflow rejection and rebuild parity/pointer tests |
| V03-KV-004 | Static-cache, byte-count, output-element, and dtype fields in `GenerationResult` | Cached, reference, Bigram, and reduced-dtype generation tests |
| V03-LOGITS-001 | `TinyGPT.forward(logits_to_keep=...)` slices hidden states before `lm_head` | Forward hook and last-logit parity test |
| V03-LOGITS-002 | Every TinyGPT generation path requests one output position | Cached/reference peak-output integration test |
| V03-DTYPE-001 | Backend policy in `resolve_inference_dtype`; `--dtype` CLI | CPU and MPS combination validation tests; real CPU/MPS smoke |
| V03-DTYPE-002 | Strict FP32 state load followed by whole-model dtype conversion; FP32 sampling | FP32-checkpoint-to-BF16 and sampling-input-dtype tests |
| V03-DTYPE-003 | Cache storage follows model dtype and reports `nbytes` | BF16 numerical tolerance and exact 2:1 byte test |
| V03-STREAM-001 | Multi-pass `_DocumentPlan` preserves file and Unicode split semantics | Single/multi/explicit-validation and Byte-BPE reference-equivalence tests |
| V03-STREAM-002 | Character chunks, lexical BPE carry, explicit BPE-none fallback | Three tokenizer-mode tests and bounded character encode calls |
| V03-STREAM-003 | `_atomic_write_token_chunks` writes bounded arrays, fsyncs, and atomically replaces | Token/byte validation, corruption rebuild, and injected-failure cleanup tests |
| V03-STREAM-004 | Chunk size excluded from identity; build metadata optional on load | Fingerprint equality and synthetic v0.2 manifest hit test |

## v0.3 acceptance-test traceability

| Acceptance item | Test evidence |
| --- | --- |
| V03-TST-001 Static Cache allocation | `test_static_kv_cache_allocates_full_capacity_and_updates_in_place` |
| V03-TST-002 In-place decode | `test_static_kv_cache_allocates_full_capacity_and_updates_in_place` |
| V03-TST-003 Static/dynamic parity | `test_static_and_dynamic_kv_cache_logits_match` |
| V03-TST-004 Static Cache rebuild | `test_generation_uses_static_cache_and_one_position_outputs` |
| V03-TST-005 Cache validation | `test_static_kv_cache_rejects_invalid_allocation_and_state` |
| V03-TST-006 Minimal logits | `test_logits_to_keep_projects_only_requested_positions` |
| V03-TST-007 Generation output peak | `test_generation_uses_static_cache_and_one_position_outputs` |
| V03-TST-008 BF16 inference | `test_cpu_bfloat16_inference_and_cache_use_half_fp32_bytes`, `test_fp32_checkpoint_can_generate_with_bfloat16_static_cache` |
| V03-TST-009 BF16 Cache memory | `test_cpu_bfloat16_inference_and_cache_use_half_fp32_bytes` |
| V03-TST-010 dtype rejection | `test_inference_dtype_validation_is_explicit` |
| V03-TST-011 Character streaming parity | `test_char_cache_build_streams_bounded_chunks_with_reference_equivalence` |
| V03-TST-012 Byte-BPE streaming parity | `test_whitespace_bpe_streaming_preserves_runs_across_read_boundaries` |
| V03-TST-013 Streaming chunk limit | `test_char_cache_build_streams_bounded_chunks_with_reference_equivalence` |
| V03-TST-014 BPE-none fallback | `test_bpe_without_pretokenization_uses_exact_document_fallback` |
| V03-TST-015 Fingerprint compatibility | `test_chunk_size_does_not_change_identity_or_v02_cache_compatibility` |
| V03-TST-016 Backward compatibility | Full v0.1/v0.2 suite, dynamic-cache parity, exact resume, and legacy checkpoint integration |

## v0.3 real memory and command-line verification

An 8,000,000-character ASCII corpus was prepared in isolated processes using both the v0.2-equivalent materialized path and the v0.3 streaming path. Both produced 7,200,001 training tokens and 800,001 validation tokens:

| Cache build path | Maximum RSS | Change |
| --- | ---: | ---: |
| v0.2-equivalent full document/list/NumPy path | 366,903,296 bytes | baseline |
| v0.3 `streaming-char`, 65,536-character chunks | 221,249,536 bytes | -39.7% |

The public prepare-data command was also forced and rerun against `configs/char.yaml`. It reported `streaming-char`, preserved the v0.2 fingerprint `6aa3e202...d785140`, returned `cache_hit=false` on rebuild and `cache_hit=true` on the second call, with the same 1,244/140 Token counts.

CPU profiling of the pre-v0.2 TinyGPT checkpoint over one 16-Token prefill and 23 decode calls produced:

| Cache implementation | `aten::cat` calls | `aten::cat` self CPU allocation |
| --- | ---: | ---: |
| v0.2 dynamic tuple Cache | 92 | 659,456 bytes |
| v0.3 static Cache | 0 | 0 bytes |

For the same 16-Token prompt and 406-token vocabulary, full logits contained 6,496 elements while `logits_to_keep=1` returned 406. Last-position logits were equal within `1e-6` (`max_abs_diff=9.536743e-7`).

Real generation with that legacy checkpoint confirmed FP32 cached/reference greedy Token equality. The static path processed 39 model-input Tokens versus 660 for the reference path, while both returned at most 406 logit elements per call. FP32 static Cache storage was 65,536 bytes; CPU BF16 and MPS FP16 each used 32,768 bytes.

## v0.2 requirement traceability

| Requirement | Implementation evidence | Verification evidence |
| --- | --- | --- |
| V02-DAT-001 | Canonical source, split-policy, EOS-policy, and tokenizer hashing in `data_cache.py` | Content, path-independence, and tokenizer-invalidation tests |
| V02-CACHE-001 | Fingerprint directory and manifest schema in `data_cache.py` | Cache-build and manifest test; real CLI smoke run |
| V02-CACHE-002 | Compact little-endian dtype selection, read-only memmap, sampled-window conversion | Dtype-boundary and mmap-batch tests |
| V02-CACHE-003 | Same-directory temporary files, atomic replace, manifest-last commit, load validation | Corrupted-binary rebuild test |
| V02-CACHE-004 | `DataConfig` cache fields and `tinyllm-prepare-data` entry point | Config compatibility tests and two-pass CLI smoke run |
| V02-RES-001 | Checkpoint format v2, `data_fingerprint`, `resume_signature`, batch RNG state | Checkpoint round-trip and exact-resume tests |
| V02-RES-002 | Ordered pre-load validation in `train_experiment` | Config-drift and data-drift rejection test |
| V02-RES-003 | Full RNG restoration plus controlled `stop_after_step` interruption | Continuous/interrupted recursive `torch.equal` test |
| V02-RES-004 | `--allow-non-exact-resume` with data identity retained | Signature override, data rejection, and legacy-resume tests |
| V02-KV-001 | Past K/V validation, concatenation, and offset causal mask in `attention.py` | Prefill, decode, shape, and invalid-cache tests |
| V02-KV-002 | Layer-wise `PastKeyValues` and absolute position offsets in `gpt.py` | Ordinary-forward and cached-forward parity tests |
| V02-KV-003 | Prefill, single-token decode, and full-window rebuild in `generate.py` | Greedy parity, work reduction, and rebuild tests |
| V02-KV-004 | Generation statistics and `--no-kv-cache` | Cached/reference integration test and real work comparison |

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

## v0.2 real command-line smoke runs

The public data-preparation command was run twice against `configs/char.yaml`. The first run created the cache and returned `cache_hit=false`; the second returned `cache_hit=true` for the same fingerprint `6aa3e202...d785140`. Both reported little-endian `uint16`, 1,244 training tokens, and 140 validation tokens.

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
