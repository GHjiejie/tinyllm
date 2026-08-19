from __future__ import annotations

from pathlib import Path

from tinyllm.tokenizer import load_tokenizer
from tinyllm.tokenizer.byte_bpe import ByteBPETokenizer
from tinyllm.tokenizer.char import CharTokenizer


def test_character_tokenizer_round_trip_and_determinism() -> None:
    text = "你好，TinyLLM! 👋\n"
    first = CharTokenizer()
    second = CharTokenizer()
    first.train(text)
    second.train(reversed([text]))
    assert first.decode(first.encode(text)) == text
    assert first.to_dict() == second.to_dict()
    assert first.bos_id is not None
    assert first.eos_id is not None
    assert first.unk_id is not None


def test_character_tokenizer_save_and_load(
    tmp_path: Path, char_tokenizer: CharTokenizer
) -> None:
    destination = tmp_path / "char.json"
    char_tokenizer.save(destination)
    restored = load_tokenizer(destination)
    text = "天地 hello"
    assert restored.to_dict() == char_tokenizer.to_dict()
    assert restored.decode(restored.encode(text)) == text


def test_byte_bpe_round_trip_for_multilingual_utf8() -> None:
    corpus = [
        "你好，世界！ hello hello lower lowest\n",
        "emoji: 👩🏽‍💻 café Ελληνικά\n",
    ]
    tokenizer = ByteBPETokenizer(
        target_vocab_size=300, min_frequency=1, pretokenization="whitespace"
    )
    tokenizer.train(corpus)
    for text in corpus + ["未见过的文本 🚀 and bytes"]:
        assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.unk_id is None
    assert tokenizer.vocab_size <= 300


def test_byte_bpe_is_deterministic_and_serializable(tmp_path: Path) -> None:
    corpus = ["low lower lowest low", "newer wider low"]
    first = ByteBPETokenizer(target_vocab_size=280, min_frequency=1)
    second = ByteBPETokenizer(target_vocab_size=280, min_frequency=1)
    first.train(corpus)
    second.train(corpus)
    assert first.to_dict() == second.to_dict()
    assert len(first.encode("low lower")) < len(b"low lower")

    destination = tmp_path / "bpe.json"
    first.save(destination)
    restored = load_tokenizer(destination)
    assert restored.to_dict() == first.to_dict()
    assert restored.decode(restored.encode("lowest 新文本")) == "lowest 新文本"


def test_byte_bpe_never_learns_across_document_boundaries() -> None:
    tokenizer = ByteBPETokenizer(
        target_vocab_size=259,
        min_frequency=1,
        pretokenization="none",
    )
    tokenizer.train(["ab", "cd"])
    learned_pairs = {(left, right) for left, right, _ in tokenizer.merges}
    assert (ord("b"), ord("c")) not in learned_pairs


def test_byte_bpe_merge_order_matches_pair_frequency() -> None:
    tokenizer = ByteBPETokenizer(
        target_vocab_size=261,
        min_frequency=1,
        pretokenization="none",
    )
    tokenizer.train("abab")
    assert tokenizer.merges == [
        (ord("a"), ord("b"), 258),
        (258, 258, 259),
    ]


def test_byte_bpe_special_tokens_do_not_participate_in_merges() -> None:
    tokenizer = ByteBPETokenizer(target_vocab_size=270, min_frequency=1)
    tokenizer.train("<bos><bos><bos>")
    special_ids = set(tokenizer.special_token_ids.values())
    assert all(
        left not in special_ids and right not in special_ids
        for left, right, _ in tokenizer.merges
    )
