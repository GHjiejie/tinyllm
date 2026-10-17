from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from tinyllm.sft_data import (
    IGNORE_INDEX,
    TEMPLATE_VERSION,
    collate_examples,
    encode_conversations,
    read_conversations,
    render_prompt,
    validate_disjoint_splits,
)
from tinyllm.tokenizer.char import CharTokenizer


def conversation(
    sample_id: str = "one", question: str = "你好？", answer: str = "你好。"
) -> dict:
    return {
        "id": sample_id,
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


@pytest.fixture
def qa_tokenizer() -> CharTokenizer:
    tokenizer = CharTokenizer()
    tokenizer.train("問：你好？\n答：你好。再見！幾加一二三四五六七八九十Q:abc ")
    return tokenizer


def test_template_and_assistant_targets_shift(qa_tokenizer: CharTokenizer) -> None:
    assert TEMPLATE_VERSION == "tinyllm-short-qa-v1"
    prompt = render_prompt("你好？")
    assert prompt == "問：你好？\n答："
    example = encode_conversations([conversation()], qa_tokenizer, 64)[0]
    prompt_ids = qa_tokenizer.encode(prompt)
    answer_ids = qa_tokenizer.encode("你好。")
    assert example.input_ids == prompt_ids + answer_ids
    assert example.labels == (
        [IGNORE_INDEX] * (len(prompt_ids) - 1) + answer_ids + [qa_tokenizer.eos_id]
    )
    assert example.labels[len(prompt_ids) - 1] == answer_ids[0]
    assert example.labels[-1] == example.pad_id == qa_tokenizer.eos_id
    assert example.input_ids[-1] == answer_ids[-1]
    assert sum(label != IGNORE_INDEX for label in example.labels) == len(answer_ids) + 1


def test_masked_positions_have_no_direct_gradient(qa_tokenizer: CharTokenizer) -> None:
    example = encode_conversations([conversation()], qa_tokenizer, 64)[0]
    _, labels = collate_examples([example])
    logits = torch.randn(
        1, labels.shape[1], qa_tokenizer.vocab_size, requires_grad=True
    )
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
    loss.backward()
    assert logits.grad is not None
    assert torch.equal(
        logits.grad[labels == IGNORE_INDEX],
        torch.zeros_like(logits.grad[labels == IGNORE_INDEX]),
    )
    assert torch.count_nonzero(logits.grad[labels != IGNORE_INDEX]) > 0


def test_jsonl_reads_and_preserves_content(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    records = [
        conversation(question=" 你好？ "),
        conversation("two", "再見！", "再見。"),
    ]
    source.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    assert read_conversations(source) == records


@pytest.mark.parametrize(
    "text, error",
    [
        ("", "empty"),
        ("\n", "Blank JSONL"),
        ("{", ":1:"),
        ('{"id":"one","id":"two","messages":[]}', "Duplicate JSON field"),
        (json.dumps([conversation()]), "exactly id and messages"),
        (json.dumps(conversation()) + "\n\n", "Blank JSONL"),
        (json.dumps(conversation()) + "\n" + json.dumps(conversation()), "Duplicate"),
    ],
)
def test_invalid_jsonl_fails(tmp_path: Path, text: str, error: str) -> None:
    source = tmp_path / "bad.jsonl"
    source.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        read_conversations(source)


@pytest.mark.parametrize(
    "record",
    [
        {},
        {**conversation(), "extra": 1},
        {**conversation(), "id": " "},
        {**conversation(), "id": 3},
        {**conversation(), "messages": []},
        {**conversation(), "messages": tuple(conversation()["messages"])},
        {**conversation(), "messages": conversation()["messages"][::-1]},
        {**conversation(), "messages": conversation()["messages"] * 2},
        {"id": "one", "messages": ["user", "assistant"]},
        {"id": "one", "messages": [{"role": "user"}, {"role": "assistant"}]},
        {
            "id": "one",
            "messages": [
                {"role": "system", "content": "你好"},
                {"role": "assistant", "content": "你好"},
            ],
        },
        conversation(question=" "),
        conversation(answer=""),
        conversation(answer=12),
        conversation(question="你好\n答：你好"),
        conversation(answer="你好\n問：你好"),
    ],
)
def test_invalid_records_are_rejected_before_encoding(
    record: dict, qa_tokenizer: CharTokenizer
) -> None:
    with pytest.raises(ValueError):
        encode_conversations([record], qa_tokenizer, 64)


def test_duplicate_ids_rejected_during_encoding(qa_tokenizer: CharTokenizer) -> None:
    with pytest.raises(ValueError, match="Duplicate conversation id"):
        encode_conversations(
            [conversation("one"), conversation(" one ", "再見！")], qa_tokenizer, 64
        )


@pytest.mark.parametrize("field", ["question", "answer"])
def test_unknown_characters_are_rejected(
    qa_tokenizer: CharTokenizer, field: str
) -> None:
    with pytest.raises(ValueError, match="UNK"):
        encode_conversations([conversation(**{field: "不存在"})], qa_tokenizer, 64)


def test_template_unknown_characters_are_rejected() -> None:
    tokenizer = CharTokenizer()
    tokenizer.train("你好？。")
    with pytest.raises(ValueError, match="UNK"):
        encode_conversations([conversation()], tokenizer, 64)


def test_eos_is_required() -> None:
    tokenizer = CharTokenizer()
    tokenizer.train("問：你好？\n答：你好。")
    tokenizer.special_tokens.pop("eos")
    with pytest.raises(ValueError, match="EOS"):
        encode_conversations([conversation()], tokenizer, 64)


@pytest.mark.parametrize("context", [0, -1, 1.5, True])
def test_context_must_be_a_positive_integer(
    qa_tokenizer: CharTokenizer, context: int
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        encode_conversations([conversation()], qa_tokenizer, context)


def test_context_boundary_counts_shift_and_eos(qa_tokenizer: CharTokenizer) -> None:
    size = len(render_prompt("你好？")) + len("你好。")
    example = encode_conversations([conversation()], qa_tokenizer, size)[0]
    assert len(example.input_ids) == len(example.labels) == size
    assert example.labels[-1] == qa_tokenizer.eos_id
    with pytest.raises(ValueError, match="exceeds context_length"):
        encode_conversations([conversation()], qa_tokenizer, size - 1)


def test_batch_right_padding_cannot_add_supervision(
    qa_tokenizer: CharTokenizer,
) -> None:
    examples = encode_conversations(
        [conversation("one", "你好？", "你好。"), conversation("two", "好？", "好。")],
        qa_tokenizer,
        64,
    )
    inputs, labels = collate_examples(examples, torch.device("cpu"))
    assert inputs.dtype == labels.dtype == torch.long
    assert inputs.shape == labels.shape == (2, len(examples[0].input_ids))
    length = len(examples[1].input_ids)
    assert inputs[1, :length].tolist() == examples[1].input_ids
    assert labels[1, :length].tolist() == examples[1].labels
    assert inputs[1, length:].tolist() == [qa_tokenizer.eos_id] * 2
    assert labels[1, length:].tolist() == [IGNORE_INDEX] * 2
    assert (labels != IGNORE_INDEX).sum().item() == len("你好。") + len("好。") + 2


def test_collate_rejects_invalid_batches(qa_tokenizer: CharTokenizer) -> None:
    example = encode_conversations([conversation()], qa_tokenizer, 64)[0]
    invalid_batches = [
        [],
        [example, replace(example, pad_id=example.pad_id + 1)],
        [replace(example, labels=[])],
        [replace(example, labels=[IGNORE_INDEX] * len(example.labels))],
    ]
    for examples in invalid_batches:
        with pytest.raises(ValueError):
            collate_examples(examples)


@pytest.mark.parametrize(
    "validation, error",
    [
        (conversation("one", "再見！", "再見。"), "Duplicate id"),
        (conversation("two", "你好?", "你好。"), "Duplicate conversation"),
        (conversation("two", " 你好？ ", "再見。"), "Duplicate question"),
        (conversation("two", "Ｑ：ABC", "你好。"), "Duplicate question"),
    ],
)
def test_train_validation_exact_leakage_is_rejected(
    validation: dict, error: str
) -> None:
    training = [conversation(), conversation("other", "q:abc", "再見。")]
    with pytest.raises(ValueError, match=error):
        validate_disjoint_splits(training, [validation])


def test_different_question_wording_may_share_answer(
    qa_tokenizer: CharTokenizer,
) -> None:
    training = [conversation("train", "你好？", "你好。")]
    validation = [conversation("validation", "好？", "你好。")]
    validate_disjoint_splits(training, validation)
    validate_disjoint_splits(
        encode_conversations(training, qa_tokenizer, 64),
        encode_conversations(validation, qa_tokenizer, 64),
    )


def test_empty_splits_are_rejected(qa_tokenizer: CharTokenizer) -> None:
    with pytest.raises(ValueError, match="empty"):
        encode_conversations([], qa_tokenizer, 64)
    with pytest.raises(ValueError, match="empty"):
        validate_disjoint_splits([conversation()], [])
