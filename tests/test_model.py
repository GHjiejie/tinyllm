from __future__ import annotations

import math

import torch

from tinyllm.config import ModelConfig
from tinyllm.model import BigramLanguageModel, TinyGPT, parameter_report
from tinyllm.train import language_model_loss


def test_bigram_and_gpt_logits_shape(tiny_gpt_config: ModelConfig) -> None:
    inputs = torch.randint(0, tiny_gpt_config.vocab_size, (3, 8))
    bigram = BigramLanguageModel(tiny_gpt_config.vocab_size)
    gpt = TinyGPT(tiny_gpt_config)
    expected = (3, 8, tiny_gpt_config.vocab_size)
    assert bigram(inputs).shape == expected
    assert gpt(inputs).shape == expected


def test_future_tokens_cannot_change_past_logits(
    tiny_gpt_config: ModelConfig,
) -> None:
    torch.manual_seed(4)
    model = TinyGPT(tiny_gpt_config).eval()
    first = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    second = torch.tensor([[1, 2, 3, 4, 8, 7, 6, 5]])
    first_logits = model(first)
    second_logits = model(second)
    torch.testing.assert_close(
        first_logits[:, :4], second_logits[:, :4], atol=1e-6, rtol=1e-6
    )


def test_initial_loss_is_close_to_log_vocab() -> None:
    torch.manual_seed(12)
    config = ModelConfig(
        type="gpt",
        vocab_size=128,
        context_length=8,
        n_layers=2,
        d_model=32,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
    )
    model = TinyGPT(config)
    inputs = torch.randint(0, config.vocab_size, (16, config.context_length))
    targets = torch.randint(0, config.vocab_size, inputs.shape)
    loss = float(language_model_loss(model(inputs), targets).detach())
    assert abs(loss - math.log(config.vocab_size)) < 0.25

    bigram = BigramLanguageModel(config.vocab_size)
    bigram_loss = float(language_model_loss(bigram(inputs), targets).detach())
    assert abs(bigram_loss - math.log(config.vocab_size)) < 0.1


def test_tiny_gpt_can_overfit_one_batch() -> None:
    torch.manual_seed(3)
    config = ModelConfig(
        type="gpt",
        vocab_size=8,
        context_length=4,
        n_layers=1,
        d_model=16,
        n_heads=4,
        d_ff=32,
        dropout=0.0,
    )
    model = TinyGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.0)
    inputs = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    targets = torch.tensor([[1, 2, 3, 0], [5, 6, 7, 4]])
    loss = torch.tensor(float("inf"))
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        loss = language_model_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < 0.05


def test_exact_parameter_count_for_target_model() -> None:
    tied = ModelConfig(
        type="gpt",
        vocab_size=4096,
        context_length=256,
        n_layers=4,
        d_model=256,
        n_heads=4,
        d_ff=1024,
        bias=True,
        tie_embeddings=True,
    )
    tied_count = parameter_report(TinyGPT(tied))["total"]
    assert tied_count == 4_273_664

    untied = ModelConfig(**{**tied.__dict__, "tie_embeddings": False})
    untied_count = parameter_report(TinyGPT(untied))["total"]
    assert untied_count == tied_count + 4096 * 256
