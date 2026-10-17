"""Strict short single-turn conversations for assistant-only fine-tuning."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tinyllm.tokenizer.base import Tokenizer

TEMPLATE_VERSION = "tinyllm-short-qa-v1"
IGNORE_INDEX = -100
_ROLE_BOUNDARY = re.compile(r"(?:^|\n)[問答]：")


@dataclass(frozen=True)
class EncodedConversation:
    """One shifted example; labels supervise answer characters and real EOS."""

    id: str
    question: str
    answer: str
    input_ids: list[int]
    labels: list[int]
    pad_id: int


def _content(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if _ROLE_BOUNDARY.search(value):
        raise ValueError(f"{name} contains a reserved template role boundary")
    return value


def render_prompt(question: str) -> str:
    """Render the same assistant generation prefix used during training."""

    return "問：" + _content(question, "question") + "\n答："


def _record_fields(record: Any) -> tuple[str, str, str]:
    if not isinstance(record, dict) or set(record) != {"id", "messages"}:
        raise ValueError("Conversation must contain exactly id and messages")
    sample_id = record["id"]
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Conversation id must be a non-empty string")
    messages = record["messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Single-turn messages must contain exactly user and assistant")
    contents: list[str] = []
    for message, role in zip(messages, ("user", "assistant"), strict=True):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("Each message must contain exactly role and content")
        if message["role"] != role:
            raise ValueError("Messages must be ordered user then assistant")
        contents.append(_content(message["content"], f"{role} content"))
    return sample_id, contents[0], contents[1]


def _fields(
    records: Sequence[dict[str, Any] | EncodedConversation],
) -> list[tuple[str, str, str]]:
    if not records:
        raise ValueError("Conversation split must not be empty")
    fields: list[tuple[str, str, str]] = []
    seen_ids: set[str] = set()
    for record in records:
        if isinstance(record, EncodedConversation):
            sample_id = record.id
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError("Conversation id must be a non-empty string")
            question = _content(record.question, "question")
            answer = _content(record.answer, "answer")
        else:
            sample_id, question, answer = _record_fields(record)
        id_key = unicodedata.normalize("NFKC", sample_id).strip()
        if id_key in seen_ids:
            raise ValueError(f"Duplicate conversation id: {sample_id!r}")
        seen_ids.add(id_key)
        fields.append((sample_id, question, answer))
    return fields


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key!r}")
        result[key] = value
    return result


def read_conversations(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL with one complete user/assistant pair per non-empty line."""

    source = Path(path)
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        try:
            if not line.strip():
                raise ValueError("Blank JSONL lines are not allowed")
            record = json.loads(line, object_pairs_hook=_unique_object)
            _record_fields(record)
        except ValueError as exc:
            raise ValueError(f"{source}:{line_number}: {exc}") from exc
        records.append(record)
    _fields(records)
    return records


def encode_conversations(
    records: Sequence[dict[str, Any]],
    tokenizer: Tokenizer,
    context_length: int,
) -> list[EncodedConversation]:
    """Encode intact examples without unknown characters or silent truncation."""

    if (
        not isinstance(context_length, int)
        or isinstance(context_length, bool)
        or context_length <= 0
    ):
        raise ValueError("context_length must be a positive integer")
    eos_id = tokenizer.eos_id
    if eos_id is None:
        raise ValueError("SFT requires a real EOS token")
    encoded: list[EncodedConversation] = []
    for sample_id, question, answer in _fields(records):
        prompt_ids = tokenizer.encode(render_prompt(question))
        answer_ids = tokenizer.encode(answer)
        if not prompt_ids or not answer_ids:
            raise ValueError(f"Conversation {sample_id!r} has no effective supervision")
        token_ids = prompt_ids + answer_ids + [eos_id]
        if tokenizer.unk_id is not None and tokenizer.unk_id in token_ids:
            raise ValueError(f"Unknown (UNK) token in conversation {sample_id!r}")
        input_ids = token_ids[:-1]
        if len(input_ids) > context_length:
            raise ValueError(
                f"Conversation {sample_id!r} needs {len(input_ids)} tokens after "
                f"shifting, exceeds context_length={context_length}"
            )
        unshifted_labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids + [eos_id]
        labels = unshifted_labels[1:]
        encoded.append(
            EncodedConversation(
                id=sample_id,
                question=question,
                answer=answer,
                input_ids=input_ids,
                labels=labels,
                pad_id=eos_id,
            )
        )
    return encoded


def collate_examples(
    examples: Sequence[EncodedConversation], device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad each conversation with EOS inputs and ignored target labels."""

    if not examples:
        raise ValueError("Cannot collate an empty conversation batch")
    pad_id = examples[0].pad_id
    for example in examples:
        if example.pad_id != pad_id:
            raise ValueError("Batch examples must share the same EOS padding token")
        if not example.input_ids or len(example.input_ids) != len(example.labels):
            raise ValueError(
                "Example input_ids and labels must have equal non-zero size"
            )
        if all(label == IGNORE_INDEX for label in example.labels):
            raise ValueError("Example has no effective supervision")
    width = max(len(example.input_ids) for example in examples)
    inputs = torch.full((len(examples), width), pad_id, dtype=torch.long, device=device)
    labels = torch.full(
        (len(examples), width), IGNORE_INDEX, dtype=torch.long, device=device
    )
    for row, example in enumerate(examples):
        length = len(example.input_ids)
        inputs[row, :length] = torch.tensor(
            example.input_ids, dtype=torch.long, device=device
        )
        labels[row, :length] = torch.tensor(
            example.labels, dtype=torch.long, device=device
        )
    return inputs, labels


def _normalized_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate_disjoint_splits(
    train: Sequence[dict[str, Any] | EncodedConversation],
    validation: Sequence[dict[str, Any] | EncodedConversation],
) -> None:
    """Reject repeated IDs, exact normalized conversations and questions."""

    training_fields = _fields(train)
    validation_fields = _fields(validation)
    ids = {unicodedata.normalize("NFKC", item[0]).strip() for item in training_fields}
    conversations = {
        (_normalized_text(question), _normalized_text(answer))
        for _, question, answer in training_fields
    }
    questions = {_normalized_text(question) for _, question, _ in training_fields}
    for sample_id, question, answer in validation_fields:
        if unicodedata.normalize("NFKC", sample_id).strip() in ids:
            raise ValueError(
                f"Duplicate id across train/validation splits: {sample_id!r}"
            )
        normalized_question = _normalized_text(question)
        if (normalized_question, _normalized_text(answer)) in conversations:
            raise ValueError(
                f"Duplicate conversation across train/validation splits: {sample_id!r}"
            )
        if normalized_question in questions:
            raise ValueError(
                f"Duplicate question across train/validation splits: {sample_id!r}"
            )
