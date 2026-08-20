from __future__ import annotations

import torch

from tinyllm.config import ModelConfig
from tinyllm.generate import generate_tokens
from tinyllm.model import TinyGPT, architecture_report
from tinyllm.tokenizer.char import CharTokenizer


class NoEosCharTokenizer(CharTokenizer):
    @property
    def eos_id(self) -> None:
        return None


class RecordingTinyGPT(TinyGPT):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.input_lengths: list[int] = []

    def forward(self, input_ids: torch.Tensor, **kwargs: object):  # type: ignore[no-untyped-def]
        self.input_lengths.append(input_ids.size(1))
        return super().forward(input_ids, **kwargs)


def _model_and_tokenizer(
    *, position_encoding: str = "rope"
) -> tuple[RecordingTinyGPT, NoEosCharTokenizer]:
    tokenizer = NoEosCharTokenizer()
    tokenizer.train("天地玄黄宇宙洪荒日月盈昃辰宿列张")
    config = ModelConfig(
        type="gpt",
        vocab_size=tokenizer.vocab_size,
        context_length=4,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=48,
        dropout=0.0,
        bias=False,
        norm_type="rmsnorm",
        position_encoding=position_encoding,
        mlp_type="swiglu",
    )
    torch.manual_seed(50)
    return RecordingTinyGPT(config).eval(), tokenizer


def test_rope_rolling_cache_evicts_without_rebuild_and_bounds_work() -> None:
    model, tokenizer = _model_and_tokenizer()
    result = generate_tokens(
        model,
        tokenizer,
        "天地玄",
        context_length=4,
        max_new_tokens=10,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=True,
    )
    assert result.model_input_tokens == 3 + 10 - 1
    assert result.model_forward_calls == 10
    assert model.input_lengths == [3] + [1] * 9
    assert result.cache_rebuilds == 0
    assert result.cache_evictions > 0
    assert result.position_encoding == "rope"
    theoretical = architecture_report(model, cache_length=4)
    assert (
        result.peak_kv_cache_bytes
        == theoretical["theoretical_kv_cache_bytes_all_layers"]
    )
    assert (
        result.peak_kv_cache_bytes_per_layer
        == (theoretical["theoretical_kv_cache_bytes_per_layer"],)
        * model.config.n_layers
    )
    assert result.position_parameters == 0
    assert result.theoretical_kv_cache_bytes_all_layers == result.peak_kv_cache_bytes


def test_rope_cached_and_reference_greedy_sequences_match_beyond_context() -> None:
    model, tokenizer = _model_and_tokenizer()
    arguments = {
        "context_length": 4,
        "max_new_tokens": 12,
        "device": torch.device("cpu"),
        "greedy": True,
    }
    cached = generate_tokens(model, tokenizer, "天地玄", use_kv_cache=True, **arguments)
    reference = generate_tokens(
        model, tokenizer, "天地玄", use_kv_cache=False, **arguments
    )
    assert cached.token_ids == reference.token_ids
    assert cached.cache_evictions > 0
    assert reference.peak_kv_cache_bytes == 0


def test_rope_cached_and_reference_sampling_match_for_fixed_seed() -> None:
    model, tokenizer = _model_and_tokenizer()
    arguments = {
        "context_length": 4,
        "max_new_tokens": 12,
        "device": torch.device("cpu"),
        "temperature": 0.7,
        "top_k": 7,
        "top_p": 0.8,
        "seed": 912,
    }
    cached = generate_tokens(model, tokenizer, "天地玄", use_kv_cache=True, **arguments)
    reference = generate_tokens(
        model, tokenizer, "天地玄", use_kv_cache=False, **arguments
    )
    assert cached.token_ids == reference.token_ids


def test_rope_long_prompt_uses_same_effective_prefill_in_both_paths() -> None:
    model, tokenizer = _model_and_tokenizer()
    arguments = {
        "context_length": 4,
        "max_new_tokens": 8,
        "device": torch.device("cpu"),
        "greedy": True,
    }
    cached = generate_tokens(
        model, tokenizer, "天地玄黄宇宙", use_kv_cache=True, **arguments
    )
    reference = generate_tokens(
        model, tokenizer, "天地玄黄宇宙", use_kv_cache=False, **arguments
    )
    assert cached.token_ids == reference.token_ids
    assert cached.model_input_tokens == 4 + 8 - 1


def test_learned_positions_keep_safe_full_window_rebuild() -> None:
    model, tokenizer = _model_and_tokenizer(position_encoding="learned")
    arguments = {
        "context_length": 4,
        "max_new_tokens": 8,
        "device": torch.device("cpu"),
        "greedy": True,
    }
    cached = generate_tokens(model, tokenizer, "天地玄", use_kv_cache=True, **arguments)
    reference = generate_tokens(
        model, tokenizer, "天地玄", use_kv_cache=False, **arguments
    )
    assert cached.token_ids == reference.token_ids
    assert cached.cache_rebuilds > 0
    assert cached.cache_evictions == 0
    assert cached.position_encoding == "learned"
    assert cached.position_parameters == 4 * 32


def test_rope_reference_uses_global_local_attention_without_a_cache() -> None:
    model, _ = _model_and_tokenizer()
    inputs = torch.arange(10).remainder(model.config.vocab_size).view(1, -1)
    logits = model(inputs, position_offset=0)
    assert logits.shape == (1, 10, model.config.vocab_size)
    assert model.input_lengths == [10]


def test_rope_rolling_cache_supports_a_one_token_context() -> None:
    original, tokenizer = _model_and_tokenizer()
    config = ModelConfig(**{**original.config.__dict__, "context_length": 1})
    model = RecordingTinyGPT(config).eval()
    result = generate_tokens(
        model,
        tokenizer,
        "天",
        context_length=1,
        max_new_tokens=5,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=True,
    )
    assert result.cache_rebuilds == 0
    assert result.cache_evictions == 4
    assert result.model_input_tokens == 5
    assert model.input_lengths == [1] * 5
