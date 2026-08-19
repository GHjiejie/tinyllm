from __future__ import annotations

import pytest
import torch

from tinyllm.config import ModelConfig
from tinyllm.generate import generate_tokens
from tinyllm.model import BigramLanguageModel, TinyGPT
from tinyllm.tokenizer.char import CharTokenizer


class NoEosCharTokenizer(CharTokenizer):
    @property
    def eos_id(self) -> None:
        return None


def _model_and_tokenizer(
    *, context_length: int = 12
) -> tuple[TinyGPT, NoEosCharTokenizer]:
    tokenizer = NoEosCharTokenizer()
    tokenizer.train("天地玄黄宇宙洪荒日月盈昃辰宿列张")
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
    torch.manual_seed(33)
    return TinyGPT(config).eval(), tokenizer


def test_kv_prefill_matches_regular_forward() -> None:
    model, tokenizer = _model_and_tokenizer()
    tokens = torch.tensor([tokenizer.encode("天地玄黄宇宙")])
    reference = model(tokens)
    cached_logits, cache = model(tokens, use_cache=True)
    torch.testing.assert_close(cached_logits, reference, atol=1e-6, rtol=1e-6)
    assert len(cache) == model.config.n_layers
    for keys, values in cache:
        assert keys.shape == values.shape == (1, 4, tokens.size(1), 8)


def test_kv_decode_matches_full_prefix_last_logits() -> None:
    model, tokenizer = _model_and_tokenizer()
    token_ids = tokenizer.encode("天地玄黄宇宙洪荒")
    prefix = torch.tensor([token_ids[:3]])
    _, cache = model(prefix, use_cache=True)
    for position in range(3, len(token_ids)):
        current = torch.tensor([[token_ids[position]]])
        cached_logits, cache = model(current, past_key_values=cache, use_cache=True)
        full_logits = model(torch.tensor([token_ids[: position + 1]]))
        torch.testing.assert_close(
            cached_logits[:, -1],
            full_logits[:, -1],
            atol=1e-5,
            rtol=1e-5,
        )


def test_kv_cache_validation_rejects_incompatible_state() -> None:
    model, tokenizer = _model_and_tokenizer(context_length=4)
    tokens = torch.tensor([tokenizer.encode("天地")])
    _, cache = model(tokens, use_cache=True)
    with pytest.raises(ValueError, match="requires use_cache"):
        model(tokens, past_key_values=cache)
    with pytest.raises(ValueError, match="exceeds context"):
        model(
            torch.tensor([tokenizer.encode("玄黄宇")]),
            past_key_values=cache,
            use_cache=True,
        )
    with pytest.raises(ValueError, match="one cache per layer"):
        model(tokens[:, :1], past_key_values=cache[:1], use_cache=True)


def test_cached_generation_matches_reference_and_processes_fewer_tokens() -> None:
    model, tokenizer = _model_and_tokenizer(context_length=16)
    cached = generate_tokens(
        model,
        tokenizer,
        "天地",
        context_length=16,
        max_new_tokens=6,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=True,
    )
    reference = generate_tokens(
        model,
        tokenizer,
        "天地",
        context_length=16,
        max_new_tokens=6,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=False,
    )
    assert cached.token_ids == reference.token_ids
    assert cached.used_kv_cache is True
    assert reference.used_kv_cache is False
    assert cached.model_forward_calls == reference.model_forward_calls == 6
    assert cached.model_input_tokens < reference.model_input_tokens
    assert cached.cache_rebuilds == 0


def test_cached_generation_rebuilds_full_sliding_window() -> None:
    model, tokenizer = _model_and_tokenizer(context_length=4)
    cached = generate_tokens(
        model,
        tokenizer,
        "天地玄",
        context_length=4,
        max_new_tokens=5,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=True,
    )
    reference = generate_tokens(
        model,
        tokenizer,
        "天地玄",
        context_length=4,
        max_new_tokens=5,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=False,
    )
    assert cached.token_ids == reference.token_ids
    assert cached.cache_rebuilds > 0
    assert cached.model_input_tokens < reference.model_input_tokens


def test_bigram_generation_automatically_uses_reference_path() -> None:
    tokenizer = NoEosCharTokenizer()
    tokenizer.train("天地玄黄")
    model = BigramLanguageModel(tokenizer.vocab_size).eval()
    result = generate_tokens(
        model,
        tokenizer,
        "天",
        context_length=4,
        max_new_tokens=2,
        device=torch.device("cpu"),
        greedy=True,
        use_kv_cache=True,
    )
    assert result.used_kv_cache is False
    assert result.used_static_kv_cache is False
    assert result.kv_cache_bytes == 0
    assert result.peak_model_output_elements == 2 * tokenizer.vocab_size
    assert result.model_dtype == "float32"
    assert result.model_forward_calls == 2
