from __future__ import annotations

import pytest

from tinyllm.config import ModelConfig
from tinyllm.tokenizer.char import CharTokenizer


@pytest.fixture
def char_tokenizer() -> CharTokenizer:
    tokenizer = CharTokenizer()
    tokenizer.train("天地玄黄，宇宙洪荒。hello world\n")
    return tokenizer


@pytest.fixture
def tiny_gpt_config(char_tokenizer: CharTokenizer) -> ModelConfig:
    return ModelConfig(
        type="gpt",
        vocab_size=char_tokenizer.vocab_size,
        context_length=8,
        n_layers=2,
        d_model=32,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        bias=True,
        tie_embeddings=True,
    )
