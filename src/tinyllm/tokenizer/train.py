"""Command-line tokenizer trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyllm.config import load_experiment_config
from tinyllm.data import load_train_validation_documents
from tinyllm.tokenizer.byte_bpe import ByteBPETokenizer
from tinyllm.tokenizer.char import CharTokenizer


def train_tokenizer(config_path: str | Path) -> Path:
    """Train only on the configured training split and save tokenizer JSON."""

    config = load_experiment_config(config_path)
    training_documents, _ = load_train_validation_documents(config.data)
    tokenizer_config = config.tokenizer
    if tokenizer_config.type == "char":
        tokenizer = CharTokenizer(tokenizer_config.special_tokens or None)
    else:
        tokenizer = ByteBPETokenizer(
            target_vocab_size=tokenizer_config.vocab_size,
            min_frequency=tokenizer_config.min_frequency,
            pretokenization=tokenizer_config.pretokenization,
            special_tokens=tokenizer_config.special_tokens or None,
        )
    tokenizer.train(training_documents)
    destination = Path(tokenizer_config.path)
    tokenizer.save(destination)
    print(
        json.dumps(
            {
                "tokenizer_type": tokenizer_config.type,
                "vocab_size": tokenizer.vocab_size,
                "path": str(destination),
                "training_documents": len(training_documents),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_tokenizer(args.config)


if __name__ == "__main__":
    main()
