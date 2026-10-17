# TinyLLM verification record

This document maps the v0.1 baseline in `REQUIREMENTS.md`, the v0.2 scope in `docs/PRD-v0.2.md`, and the implemented v0.3 scope in `docs/PRD-v0.3.md` to durable implementation, test, package, and smoke-run evidence.

## Answers and Token probabilities after every update (2026-10-18)

Training-trace schema 2 adds real model observations at step 0 and after every update. Each state answers the same question using dropout-disabled, CPU/FP32 greedy decoding with a 24-new-Token limit, no filtering and no KV Cache. Generated records preserve every ID, special Token, raw full-vocabulary probability, log probability, Top 5 candidates and retained/dropped context length. A separate teacher-forced pass holds every reference-answer prefix fixed, including the EOS target, to provide comparable probabilities and NLLs across all steps. These observations consume no training RNG and leave the optimizer trajectory unchanged. The portable default snapshot now contains the baseline and one updated state (930,090 bytes).

The response panel shows every recorded answer, adjacent-step or step-0 comparisons, per-Token generation details, fixed-prefix probability differences in percentage points, and a common 0–100% probability curve. Free-generation probabilities explicitly belong to each state's own prefix; they are not subtracted across diverging contexts. Top 5 values retain their full-vocabulary mass. Only a terminating EOS is hidden from answer body text, with the EOS Token and stop reason separately visible; other special Tokens remain visible. Local browsing of captured states does not send a training request.

Validation: **371 Python tests passed**, overall statement coverage **88.84%** (training tensor worker **98.68%**), and **284 frontend tests passed**. Four registered models each completed and parsed 12 real updates; minimum/maximum hyperparameter boundary experiments also parsed. An independent check against the original `generate_tokens(use_kv_cache=False)` matched the default baseline and first update's 48 generated IDs/probabilities/log probabilities exactly, with all eight fixed-reference targets matching direct forward values. Tests cover EOS early stopping and direct-EOS empty bodies, special Token visibility, full-prefix sliding windows, unfiltered candidate mass, fixed-reference alignment, RNG/parameter immutability and unchanged training trajectories. Source checkpoint hashes remained unchanged. Coverage gates, Ruff lint/format, lock/package checks, TypeScript/Vite build and diff integrity passed. The frontend build retains nonblocking Lucide directive warnings and reports a roughly 511 kB main chunk.

Browser verification executed all twelve steps from the registered pretraining checkpoint. The initial answer was novel-style continuation, steps 1–6 changed non-monotonically, and steps 7–12 generated `你好。` followed by EOS. For the fixed prefixes predicting `你`, `好`, `。` and EOS, step-12 probabilities were **0.9861357**, **0.9878500**, **0.9958550** and **0.4600116**. The first target's initial probability was **0.0008570**. These are fitting results for the training sample, not held-out dialogue accuracy. Checks also covered step-0 self-comparison (zero differences), local history selection without increasing training steps, actual generated-prefix inspection, EOS probability selection, baseline-versus-latest comparison, and 320px layout with keyboard horizontal table scrolling and no document overflow. A production build without an API displayed labeled step-0/1 snapshots, disabled new training, allowed local probability inspection, and retained the captured answers under an explicit old-result label after a different question failed.

The twelve-step browser audit exposed two numerical boundary cases, both fixed with regressions: FP32 reductions can differ from the norm-scaling identity by approximately 3.7e-5, so only the two norm-scaling comparisons use a 1e-4 tolerance; elementwise clipping, weights and AdamW retain their original tolerance. Per-position training NLL now uses the same flattened cross-entropy kernel as the scalar objective, eliminating a visible sum/mean discrepancy in the initial SFT model without changing any gradients, updates or answers.

## Loss, backward pass and parameter update inspection (2026-10-18)

The training-step view runs the existing assistant/EOS-only objective and optimizer builder on a disposable CPU/FP32 checkpoint copy. It captures real per-position cross-entropy and logits gradients, 30 activation/gradient observation points through all four blocks, global parameter-gradient clipping, unique-parameter update statistics, and a selected full parameter row (or complete one-dimensional parameter). The scalar AdamW inspector exposes previous and updated moments, bias correction, decoupled weight decay, adaptive updates and actual before/after weights. Tied embedding/output weights are counted once. Prompt logits have zero direct loss gradient while prompt representations can still receive gradients through causal attention.

Each experiment starts a fresh AdamW optimizer and supports 1–12 continuous steps with fixed seed and training-mode dropout. Stateless requests deterministically replay and extend the same trajectory; optimizer moments persist within that replay. Changing a token, parameter row or historical inspection step leaves the trajectory unchanged. History buttons select a past step, while the next-step button extends the latest completed step. This is a short teaching experiment on one QA sample, not a resumed historical optimizer or an independent quality benchmark. Original checkpoint SHA-256 hashes remain unchanged.

Validation: **364 Python tests passed**, overall statement coverage **88.75%**, and **234 frontend tests passed**. The new service has 100% statement coverage and the tensor worker 98.44%. Existing per-module coverage gates, Ruff lint/format, dependency lock check, Python package build, TypeScript/Vite build and diff integrity passed. Independent reference computation matched two continuous steps' losses, raw/clipped gradients, AdamW moments and updated parameter rows exactly. Tests cover all registered checkpoint families, deterministic replay, masked loss/EOS alignment, different selectors, hyperparameters, clipping and no-clipping cases, source immutability, malformed requests, timeout/concurrency and client cancellation/response validation.

For the default pretraining checkpoint and `你好。` → `你好。`, step 1 has 11 input tokens and four supervised targets including EOS: training loss **8.6661987**, fixed-sample eval loss **9.0207024 → 5.5316019**, and global gradient norm **30.5229607 → 0.9999995**. The selected parameter's AdamW reconstruction maximum error is **2.98e-8**, with zero masked logits gradients. Eval runs disable dropout so the before/after comparison isolates the updated weights; training loss retains dropout and can differ. Neither loss is guaranteed to decrease every step.

Browser checks executed steps 1–4, inspected step 1 while preserving three completed steps, then correctly extended to step 4. Token position 0 had zero logits gradient and nonzero input-activation gradient; all 256 dimensions were accessible by keyboard. Parameter inspection exercised tied embedding row 195, `final_norm.bias` (one-dimensional, no decay), and QKV matrix row 1 without changing the completed step count. Unknown `🙂` returned a recoverable, explicit UNK error with input and prior results preserved. The 320px layout had no document overflow. A production build with the backend stopped showed only the labeled default one-step capture and disabled further training/recapture; a different input preserved that snapshot on failure, and reconnect/retry returned a live result for the new input. The portable recording can be regenerated with `scripts/export_training_trace.py`.

## Token-to-Transformer forward inspection (2026-10-18)

The model-internals view observes actual registered checkpoints in a read-only CPU/FP32 worker. Removable hooks capture token and position embeddings, each block's normalization, QKV, causal attention weights, weighted values, output projection, residuals, GELU MLP, final normalization and logits. Full vectors are preserved; the client validates dimensions, row identity, causal masks, softmax consistency and residual sums before rendering. The request selects one observed position while the model still computes all positions. Selected-position predictions and final-position next-token predictions remain distinct.

Validation: **308 Python tests passed**, overall statement coverage **88.10%**, and **109 frontend tests passed**. The trace service has 100% statement coverage and its tensor worker 90%; existing per-module gates, Ruff, lockfile/package checks, TypeScript/Vite build and diff integrity passed. An independent audit loaded the actual v3 checkpoint and confirmed every serialized input ID, embedding/position/sum value and Top10 logit/probability exactly matched a direct forward pass. All reconstruction errors were zero and model parameters/checkpoint bytes remained unchanged. Tests also cover unknown Unicode, literal special-token text, position-independent observation, fixed model registration, malformed requests, origin checks, concurrency and timeouts.

Browser checks exercised first-load recovery, raw/chat templates, changed-input/old-result labeling, repeated `你` mapping to ID 195 with identical token embeddings but different position embeddings, `🙂` mapping to UNK ID 2, arbitrary Token selection, four layers, four heads, future weights of zero, all 528 FFN dimensions, keyboard dimension inspection, both prediction positions, 56-character input protection, and 320px layout without horizontal overflow. Offline production browsing showed only the labeled default captured example, disabled other observed positions, and preserved the old result when a different input could not be computed. React StrictMode startup is deferred to prevent duplicate inference; bounded, cancellable retries handle temporary HTTP 409 responses.

The portable 454,754-byte trace is a captured example for `你好。` with its eight-token chat prefix, not a calculator for arbitrary offline input. Live tracing explicitly supports the learned-position / LayerNorm / MHA / GELU architecture used by the four registered checkpoints; unsupported configurations are rejected. This view observes a forward pass, without training loss, backpropagation or optimizer updates.

## Full training lifecycle dashboard (2026-10-18)

The default frontend now exposes eight recorded stages: corpus preparation, tokenization/splitting, pretraining, SFT, development validation, checkpoint selection, independent testing, and error-driven iteration. `lifecycle.py` collects JSON/JSONL records without loading weights, resolves SFT ancestry from recorded base checkpoints, separates token- and example-weighted objectives, and reports missing/corrupt inputs. The portable snapshot contains four training runs, eleven datasets, and all 120 two-model test answers. Local inference accepts only the three registered SFT checkpoint IDs, with vocabulary/role/length checks, concurrency limits and a subprocess timeout.

Validation: **282 Python tests passed**, overall statement coverage **87.85%** (lifecycle collector/API **91%**), and **50 frontend tests passed**. Existing per-module coverage gates, Ruff lint/format, lockfile check, Python package build, TypeScript/Vite build and diff integrity passed. Browser checks covered desktop and 320px layouts without document overflow, eight-stage navigation, data selection, best 600 versus latest 3000, keyboard curve inspection, category/result/search filters, pagination and empty results. Actual CPU chat returned `你好。` from the step-2000 checkpoint; unsupported characters produced a recoverable error. With the backend stopped, the production build retained the full labeled snapshot and disabled inference; reconnecting restored live data and chat.

The lifecycle view tracks these recorded experiments at their documented paths. Pretraining remains controllable from the existing workbench, while starting a new SFT run remains a CLI operation. Historical reference matching is presented as a conservative test metric, not general dialogue accuracy.

## Short-QA optimization and frozen test (2026-10-18)

The follow-up adds optional per-example assistant loss weighting, explicit selection-metric metadata, contrastive QA curricula and an independent benchmark with frozen rubric hashes, recursive SFT-ancestor identities and train/development question-overlap checks. Default token-weighted SFT behavior is retained.

Final verification: **263 tests passed**, statement coverage **87.58%**, all existing per-module coverage gates passed. Ruff lint/format, dataset regeneration checks, dependency lock check, package build and diff integrity passed. Additional tests verify equal influence of short/long answers, ignored-label gradients, selection-metric consistency, frozen rubric annotations, full-string scoring, input protection, checkpoint ancestry and the real multi-model CLI path.

The selected model was fixed before independent inference on 120 new questions. Frozen-reference matching increased from **2/120 to 24/120**; both models stopped through EOS on 120/120, with zero input/output UNK and no prompt truncation. The unchanged 200-example development set was used for training decisions and was not counted as an independent test. Arithmetic and relation errors remain substantial; conservative reference mismatches are not all semantic errors. Full training versions, limitations and every real answer are preserved in [the optimization experiment](experiments/short-qa-optimization.md), [all results](experiments/short-qa-optimization-results.md) and [raw JSON](experiments/short-qa-optimization-results.json).

## Minimal single-turn SFT verification (2026-10-18)

The minimal full-parameter SFT subset is implemented independently of the remaining v0.7 proposal. `sft_data.py` enforces complete single-turn boundaries, shifted assistant/EOS labels, right padding, vocabulary/context checks and train/validation separation. `sft.py` starts a fresh optimizer and schedule from unchanged base weights, saves separate checkpoints and records source/template identities. `sft_evaluate.py` preserves all generated special tokens, verifies comparison identities, and reports every validation and probe answer.

Validation: **225 tests passed**, including 64 SFT data/training/evaluation cases; overall statement coverage **87.39%**, with all per-module coverage gates passing. Ruff lint/format, dependency lock check, dataset regeneration check and package build also passed. Tests cover mask gradients and EOS alignment, padding-independent token-weighted loss, fresh base initialization/optimizer counters, decreasing supervised loss, base-file immutability, mismatch rejection, visible unknown tokens, finite evaluation and chat/compare paths.

The real MPS experiment used the existing 3,281,728-parameter Chinese checkpoint, 160 short training pairs and 800 updates (40 dataset passes). Assistant validation loss fell from 7.3247 to 1.3999; 32/32 validation generations stopped via EOS, compared with 0/32 for the base. Reference exact matches were 4/32 and separate boundary probes remained poor. The validation set also selected the checkpoint, so these are adaptation and mechanism results, not independent general-chat benchmarks. Full settings and all outputs are recorded in [the experiment](experiments/short-qa-sft.md) and [its raw report](experiments/short-qa-sft-results.json).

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
