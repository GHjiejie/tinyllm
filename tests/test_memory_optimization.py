from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from tinyllm.checkpoint import save_checkpoint
from tinyllm.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TokenizerConfig,
    TrainingConfig,
)
from tinyllm.generate import generate_from_checkpoint, generate_tokens
from tinyllm.model import StaticKVCache, TinyGPT
from tinyllm.model.attention import StaticLayerKVCache
from tinyllm.runtime import resolve_inference_dtype
from tinyllm.tokenizer.char import CharTokenizer


class NoEosCharTokenizer(CharTokenizer):
    @property
    def eos_id(self) -> None:
        return None


def _model_and_tokenizer(
    *, context_length: int = 12
) -> tuple[TinyGPT, NoEosCharTokenizer]:
    tokenizer = NoEosCharTokenizer()
    tokenizer.train("天地玄黄宇宙洪荒日月盈昴辰宿列张")
    config = ModelConfig(
        type="gpt",
        vocab_size=tokenizer.vocab_size,
        context_length=context_length,
        n_layers=2,
        d_model=32,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    torch.manual_seed(91)
    return TinyGPT(config).eval(), tokenizer


def _cache_pointers(cache: StaticKVCache) -> tuple[int, ...]:
    return tuple(
        tensor.data_ptr()
        for layer in cache.layers
        for tensor in (layer.keys, layer.values)
    )


@torch.inference_mode()
def test_static_kv_cache_allocates_full_capacity_and_updates_in_place() -> None:
    model, tokenizer = _model_and_tokenizer(context_length=8)
    cache = model.allocate_kv_cache(batch_size=1)
    expected_shape = (1, 4, 8, 8)
    expected_bytes = 2 * 2 * 1 * 4 * 8 * 8 * 4
    assert cache.length == 0
    assert cache.capacity == 8
    assert cache.nbytes == expected_bytes
    assert all(
        layer.keys.shape == layer.values.shape == expected_shape
        for layer in cache.layers
    )
    pointers = _cache_pointers(cache)

    prefix = torch.tensor([tokenizer.encode("天地玄")])
    logits, returned = model(
        prefix,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    assert returned is cache
    assert logits.shape == (1, 1, tokenizer.vocab_size)
    assert cache.length == 3
    assert _cache_pointers(cache) == pointers

    for token_id in tokenizer.encode("黄宇宙"):
        _, returned = model(
            torch.tensor([[token_id]]),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        assert returned is cache
        assert _cache_pointers(cache) == pointers
    assert cache.length == 6

    cache.reset()
    assert cache.length == 0
    _, returned = model(
        prefix,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    assert returned is cache
    assert _cache_pointers(cache) == pointers


@torch.inference_mode()
def test_static_and_dynamic_kv_cache_logits_match() -> None:
    model, tokenizer = _model_and_tokenizer()
    prefix = torch.tensor([tokenizer.encode("天地玄")])
    static_cache = model.allocate_kv_cache(batch_size=1)
    static_logits, returned_static = model(
        prefix,
        past_key_values=static_cache,
        use_cache=True,
        logits_to_keep=1,
    )
    dynamic_logits, dynamic_cache = model(prefix, use_cache=True, logits_to_keep=1)
    assert returned_static is static_cache
    torch.testing.assert_close(static_logits, dynamic_logits)

    for token_id in tokenizer.encode("黄宇宙洪"):
        current = torch.tensor([[token_id]])
        static_logits, returned_static = model(
            current,
            past_key_values=static_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        dynamic_logits, dynamic_cache = model(
            current,
            past_key_values=dynamic_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        assert returned_static is static_cache
        torch.testing.assert_close(static_logits, dynamic_logits)


@torch.inference_mode()
def test_static_kv_cache_never_concatenates_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, tokenizer = _model_and_tokenizer()
    cache = model.allocate_kv_cache(batch_size=1)
    prefix = torch.tensor([tokenizer.encode("天地玄")])
    model(prefix, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def reject_cat(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise AssertionError("static KV cache must not call torch.cat")

    monkeypatch.setattr(torch, "cat", reject_cat)
    model(
        torch.tensor([tokenizer.encode("黄")]),
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )


def test_static_kv_cache_rejects_invalid_allocation_and_state() -> None:
    model, tokenizer = _model_and_tokenizer(context_length=4)
    with pytest.raises(ValueError, match="batch_size"):
        model.allocate_kv_cache(0)
    with pytest.raises(ValueError, match="must match TinyGPT"):
        model.allocate_kv_cache(1, dtype=torch.bfloat16)

    cache = model.allocate_kv_cache(1)
    with pytest.raises(ValueError, match="inference-only"):
        model(
            torch.tensor([tokenizer.encode("天")]),
            past_key_values=cache,
            use_cache=True,
        )

    with torch.inference_mode():
        cache._length = 5
        with pytest.raises(ValueError, match="outside its capacity"):
            model(
                torch.tensor([tokenizer.encode("天")]),
                past_key_values=cache,
                use_cache=True,
            )

        cache = model.allocate_kv_cache(1)
        with pytest.raises(ValueError, match="shape does not match"):
            model(
                torch.tensor([tokenizer.encode("天"), tokenizer.encode("地")]),
                past_key_values=cache,
                use_cache=True,
            )

        meta_cache = StaticKVCache(
            layers=tuple(
                StaticLayerKVCache(
                    keys=torch.empty_like(layer.keys, device="meta"),
                    values=torch.empty_like(layer.values, device="meta"),
                )
                for layer in cache.layers
            )
        )
        with pytest.raises(ValueError, match="device does not match"):
            model(
                torch.tensor([tokenizer.encode("天")]),
                past_key_values=meta_cache,
                use_cache=True,
            )

        full_context = torch.tensor([tokenizer.encode("天地玄黄")])
        _, returned = model(
            full_context,
            past_key_values=cache,
            use_cache=True,
        )
        assert returned is cache
        pointers = _cache_pointers(cache)
        snapshots = tuple(
            tensor.clone()
            for layer in cache.layers
            for tensor in (layer.keys, layer.values)
        )
        with pytest.raises(ValueError, match="exceeds context length"):
            model(
                torch.tensor([tokenizer.encode("宇")]),
                past_key_values=cache,
                use_cache=True,
            )
        assert cache.length == cache.capacity
        assert _cache_pointers(cache) == pointers
        current_storage = tuple(
            tensor for layer in cache.layers for tensor in (layer.keys, layer.values)
        )
        assert all(
            torch.equal(tensor, snapshot)
            for tensor, snapshot in zip(current_storage, snapshots, strict=True)
        )


def test_logits_to_keep_projects_only_requested_positions() -> None:
    model, tokenizer = _model_and_tokenizer()
    inputs = torch.tensor([tokenizer.encode("天地玄黄宇")])
    reference = model(inputs)
    projected_shapes: list[torch.Size] = []

    def capture_shape(
        _module: torch.nn.Module,
        hook_inputs: tuple[torch.Tensor, ...],
        _output: torch.Tensor,
    ) -> None:
        projected_shapes.append(hook_inputs[0].shape)

    handle = model.lm_head.register_forward_hook(capture_shape)
    try:
        last_logits = model(inputs, logits_to_keep=1)
    finally:
        handle.remove()
    torch.testing.assert_close(last_logits, reference[:, -1:, :])
    assert projected_shapes == [torch.Size((1, 1, model.config.d_model))]
    with pytest.raises(ValueError, match="logits_to_keep"):
        model(inputs, logits_to_keep=0)
    with pytest.raises(ValueError, match="logits_to_keep"):
        model(inputs, logits_to_keep=inputs.size(1) + 1)


def test_generation_uses_static_cache_and_one_position_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, tokenizer = _model_and_tokenizer(context_length=8)
    cache = model.allocate_kv_cache(batch_size=1)
    pointers = _cache_pointers(cache)
    monkeypatch.setattr(model, "allocate_kv_cache", lambda batch_size: cache)
    cached = generate_tokens(
        model,
        tokenizer,
        "天地玄",
        context_length=8,
        max_new_tokens=7,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=True,
    )
    reference = generate_tokens(
        model,
        tokenizer,
        "天地玄",
        context_length=8,
        max_new_tokens=7,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=False,
    )
    assert cached.token_ids == reference.token_ids
    assert cached.used_static_kv_cache is True
    assert reference.used_static_kv_cache is False
    assert cached.kv_cache_bytes > 0
    assert reference.kv_cache_bytes == 0
    assert cached.peak_model_output_elements == tokenizer.vocab_size
    assert reference.peak_model_output_elements == tokenizer.vocab_size
    assert cached.cache_rebuilds > 0
    assert _cache_pointers(cache) == pointers


@torch.inference_mode()
def test_cpu_bfloat16_inference_and_cache_use_half_fp32_bytes() -> None:
    fp32_model, tokenizer = _model_and_tokenizer()
    bf16_model = copy.deepcopy(fp32_model).to(dtype=torch.bfloat16)
    inputs = torch.tensor([tokenizer.encode("天地玄黄")])

    fp32_logits = fp32_model(inputs, logits_to_keep=1)
    bf16_cache = bf16_model.allocate_kv_cache(1)
    bf16_logits, returned = bf16_model(
        inputs,
        past_key_values=bf16_cache,
        use_cache=True,
        logits_to_keep=1,
    )
    assert returned is bf16_cache
    assert next(bf16_model.parameters()).dtype == torch.bfloat16
    assert bf16_model.blocks[0].attention.causal_mask.dtype == torch.bool
    assert all(layer.keys.dtype == torch.bfloat16 for layer in bf16_cache.layers)
    torch.testing.assert_close(bf16_logits.float(), fp32_logits, atol=2e-2, rtol=2e-2)

    fp32_cache = fp32_model.allocate_kv_cache(1)
    assert bf16_cache.nbytes * 2 == fp32_cache.nbytes
    decode_logits, returned = bf16_model(
        torch.tensor([tokenizer.encode("宇")]),
        past_key_values=bf16_cache,
        use_cache=True,
        logits_to_keep=1,
    )
    assert returned is bf16_cache
    assert decode_logits.dtype == torch.bfloat16


def test_reduced_dtype_generation_converts_logits_to_float32_for_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, tokenizer = _model_and_tokenizer()
    model = model.to(dtype=torch.bfloat16)
    sampled_dtypes: list[torch.dtype] = []

    def capture_sampling_dtype(logits: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        sampled_dtypes.append(logits.dtype)
        return torch.argmax(logits, dim=-1, keepdim=True)

    monkeypatch.setattr("tinyllm.generate.sample_next_token", capture_sampling_dtype)
    result = generate_tokens(
        model,
        tokenizer,
        "天地",
        context_length=model.config.context_length,
        max_new_tokens=3,
        device=torch.device("cpu"),
        greedy=True,
    )
    assert len(result.new_token_ids) == 3
    assert sampled_dtypes == [torch.float32] * 3


def test_inference_dtype_validation_is_explicit(tmp_path: Path) -> None:
    cpu = torch.device("cpu")
    assert resolve_inference_dtype("float32", cpu) == torch.float32
    assert resolve_inference_dtype("bfloat16", cpu) == torch.bfloat16
    with pytest.raises(ValueError, match="float16 inference is not supported on CPU"):
        resolve_inference_dtype("float16", cpu)
    with pytest.raises(ValueError, match="Inference dtype"):
        resolve_inference_dtype("int8", cpu)
    assert resolve_inference_dtype("float16", torch.device("mps")) == torch.float16
    with pytest.raises(ValueError, match="bfloat16 inference is not supported on MPS"):
        resolve_inference_dtype("bfloat16", torch.device("mps"))
    with pytest.raises(ValueError, match="float16 inference is not supported on CPU"):
        generate_from_checkpoint(
            tmp_path / "missing.pt",
            "",
            device_name="cpu",
            dtype_name="float16",
        )


def test_fp32_checkpoint_can_generate_with_bfloat16_static_cache(
    tmp_path: Path,
) -> None:
    model, tokenizer = _model_and_tokenizer()
    optimizer = torch.optim.AdamW(model.parameters())
    experiment = ExperimentConfig(
        name="bf16-inference",
        seed=7,
        data=DataConfig(train_files=(str(tmp_path / "unused.txt"),)),
        tokenizer=TokenizerConfig(type="char"),
        model=model.config,
        training=TrainingConfig(device="cpu"),
    )
    checkpoint_path = tmp_path / "fp32.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        step=0,
        tokens_seen=0,
        config=experiment.to_dict(),
        tokenizer=tokenizer,
        tokenizer_path=None,
        data_fingerprint="data",
        resume_signature_value="resume",
        best_validation_loss=None,
    )

    result = generate_from_checkpoint(
        checkpoint_path,
        "天地",
        device_name="cpu",
        dtype_name="bfloat16",
        max_new_tokens=2,
        greedy=True,
    )
    assert result.model_dtype == "bfloat16"
    assert result.used_static_kv_cache is True
    assert result.kv_cache_bytes > 0
