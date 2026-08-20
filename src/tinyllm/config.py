"""Typed configuration loading and validation for TinyLLM experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


def _unknown_keys(data: dict[str, Any], allowed: set[str], section: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {section}: {', '.join(unknown)}")


@dataclass(frozen=True)
class DataConfig:
    """Raw text inputs and train/validation split behavior."""

    train_files: tuple[str, ...]
    validation_files: tuple[str, ...] = ()
    validation_fraction: float = 0.1
    encoding: str = "utf-8"
    cleaning: str = "none"
    add_eos_between_documents: bool = True
    cache_enabled: bool = True
    cache_dir: str = "artifacts/token-cache"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataConfig:
        _unknown_keys(
            data,
            {
                "train_files",
                "validation_files",
                "validation_fraction",
                "encoding",
                "cleaning",
                "add_eos_between_documents",
                "cache_enabled",
                "cache_dir",
            },
            "data",
        )
        train_files = tuple(str(path) for path in data.get("train_files", ()))
        if not train_files:
            raise ValueError("data.train_files must contain at least one path")
        validation_files = tuple(str(path) for path in data.get("validation_files", ()))
        validation_fraction = float(data.get("validation_fraction", 0.1))
        if validation_files:
            validation_fraction = 0.0
        elif not 0.0 < validation_fraction < 1.0:
            raise ValueError(
                "data.validation_fraction must be between 0 and 1 when no "
                "validation files are supplied"
            )
        cleaning = str(data.get("cleaning", "none"))
        if cleaning != "none":
            raise ValueError(
                "data.cleaning currently supports only 'none'; preprocessing "
                "must be explicit rather than silently changing corpus text"
            )
        return cls(
            train_files=train_files,
            validation_files=validation_files,
            validation_fraction=validation_fraction,
            encoding=str(data.get("encoding", "utf-8")),
            cleaning=cleaning,
            add_eos_between_documents=bool(data.get("add_eos_between_documents", True)),
            cache_enabled=bool(data.get("cache_enabled", True)),
            cache_dir=str(data.get("cache_dir", "artifacts/token-cache")),
        )


@dataclass(frozen=True)
class TokenizerConfig:
    """Tokenizer training and persistence configuration."""

    type: str = "char"
    path: str = "artifacts/tokenizer.json"
    vocab_size: int = 4096
    min_frequency: int = 2
    pretokenization: str = "whitespace"
    special_tokens: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenizerConfig:
        _unknown_keys(
            data,
            {
                "type",
                "path",
                "vocab_size",
                "min_frequency",
                "pretokenization",
                "special_tokens",
            },
            "tokenizer",
        )
        tokenizer_type = str(data.get("type", "char")).lower()
        if tokenizer_type not in {"char", "byte_bpe"}:
            raise ValueError("tokenizer.type must be 'char' or 'byte_bpe'")
        vocab_size = int(data.get("vocab_size", 4096))
        if vocab_size <= 0:
            raise ValueError("tokenizer.vocab_size must be positive")
        min_frequency = int(data.get("min_frequency", 2))
        if min_frequency <= 0:
            raise ValueError("tokenizer.min_frequency must be positive")
        pretokenization = str(data.get("pretokenization", "whitespace"))
        if pretokenization not in {"none", "whitespace"}:
            raise ValueError("tokenizer.pretokenization must be 'none' or 'whitespace'")
        special_tokens = {
            str(name): str(value)
            for name, value in data.get("special_tokens", {}).items()
        }
        return cls(
            type=tokenizer_type,
            path=str(data.get("path", "artifacts/tokenizer.json")),
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            pretokenization=pretokenization,
            special_tokens=special_tokens,
        )


@dataclass(frozen=True)
class ModelConfig:
    """Bigram or decoder-only Transformer architecture configuration."""

    type: str = "gpt"
    vocab_size: int = 0
    context_length: int = 256
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    dropout: float = 0.0
    bias: bool = True
    tie_embeddings: bool = True
    norm_type: str = "layernorm"
    norm_epsilon: float = 1.0e-5
    position_encoding: str = "learned"
    rope_base: float = 10000.0
    mlp_type: str = "gelu"
    n_kv_heads: int | None = None

    def __post_init__(self) -> None:
        """Canonicalize direct construction as well as YAML-loaded configs."""

        object.__setattr__(self, "type", self.type.lower())
        object.__setattr__(self, "norm_type", self.norm_type.lower())
        object.__setattr__(self, "position_encoding", self.position_encoding.lower())
        object.__setattr__(self, "mlp_type", self.mlp_type.lower())
        if self.n_kv_heads is None:
            object.__setattr__(self, "n_kv_heads", self.n_heads)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        _unknown_keys(
            data,
            {
                "type",
                "vocab_size",
                "context_length",
                "n_layers",
                "d_model",
                "n_heads",
                "d_ff",
                "dropout",
                "bias",
                "tie_embeddings",
                "norm_type",
                "norm_epsilon",
                "position_encoding",
                "rope_base",
                "mlp_type",
                "n_kv_heads",
            },
            "model",
        )
        config = cls(
            type=str(data.get("type", "gpt")).lower(),
            vocab_size=int(data.get("vocab_size", 0)),
            context_length=int(data.get("context_length", 256)),
            n_layers=int(data.get("n_layers", 4)),
            d_model=int(data.get("d_model", 256)),
            n_heads=int(data.get("n_heads", 4)),
            d_ff=int(data.get("d_ff", 1024)),
            dropout=float(data.get("dropout", 0.0)),
            bias=bool(data.get("bias", True)),
            tie_embeddings=bool(data.get("tie_embeddings", True)),
            norm_type=str(data.get("norm_type", "layernorm")),
            norm_epsilon=float(data.get("norm_epsilon", 1.0e-5)),
            position_encoding=str(data.get("position_encoding", "learned")),
            rope_base=float(data.get("rope_base", 10000.0)),
            mlp_type=str(data.get("mlp_type", "gelu")),
            n_kv_heads=(
                None if data.get("n_kv_heads") is None else int(data["n_kv_heads"])
            ),
        )
        config.validate(allow_missing_vocab=True)
        return config

    def with_vocab_size(self, vocab_size: int) -> ModelConfig:
        if self.vocab_size not in {0, vocab_size}:
            raise ValueError(
                f"Configured vocab_size {self.vocab_size} does not match "
                f"tokenizer vocab_size {vocab_size}"
            )
        config = replace(self, vocab_size=vocab_size)
        config.validate()
        return config

    def validate(self, *, allow_missing_vocab: bool = False) -> None:
        if self.type not in {"bigram", "gpt"}:
            raise ValueError("model.type must be 'bigram' or 'gpt'")
        if not allow_missing_vocab and self.vocab_size <= 0:
            raise ValueError("model.vocab_size must be positive")
        if self.context_length <= 0:
            raise ValueError("model.context_length must be positive")
        if self.norm_type not in {"layernorm", "rmsnorm"}:
            raise ValueError("model.norm_type must be 'layernorm' or 'rmsnorm'")
        if self.position_encoding not in {"learned", "rope"}:
            raise ValueError("model.position_encoding must be 'learned' or 'rope'")
        if self.mlp_type not in {"gelu", "swiglu"}:
            raise ValueError("model.mlp_type must be 'gelu' or 'swiglu'")
        if self.norm_epsilon <= 0:
            raise ValueError("model.norm_epsilon must be positive")
        if self.rope_base <= 1:
            raise ValueError("model.rope_base must be greater than 1")
        if self.type == "gpt":
            for name in ("n_layers", "d_model", "n_heads", "d_ff"):
                if getattr(self, name) <= 0:
                    raise ValueError(f"model.{name} must be positive")
            if self.d_model % self.n_heads != 0:
                raise ValueError("model.d_model must be divisible by model.n_heads")
            if self.n_kv_heads is None:
                raise RuntimeError("model.n_kv_heads was not normalized")
            if not 1 <= self.n_kv_heads <= self.n_heads:
                raise ValueError("model.n_kv_heads must be between 1 and model.n_heads")
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError("model.n_heads must be divisible by model.n_kv_heads")
            head_dim = self.d_model // self.n_heads
            if self.position_encoding == "rope" and head_dim % 2 != 0:
                raise ValueError("RoPE requires an even attention head dimension")
            if not 0.0 <= self.dropout < 1.0:
                raise ValueError("model.dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization, evaluation, logging, and checkpoint settings."""

    batch_size: int = 16
    max_steps: int = 1000
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    gradient_clip: float | None = 1.0
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    eval_interval: int = 100
    eval_batches: int = 10
    log_interval: int = 10
    checkpoint_interval: int = 500
    checkpoint_dir: str = "checkpoints"
    log_path: str = "logs/metrics.jsonl"
    device: str = "auto"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingConfig:
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        _unknown_keys(data, allowed, "training")
        gradient_clip = data.get("gradient_clip", 1.0)
        config = cls(
            batch_size=int(data.get("batch_size", 16)),
            max_steps=int(data.get("max_steps", 1000)),
            learning_rate=float(data.get("learning_rate", 3e-4)),
            min_learning_rate=float(data.get("min_learning_rate", 3e-5)),
            weight_decay=float(data.get("weight_decay", 0.1)),
            gradient_clip=(None if gradient_clip is None else float(gradient_clip)),
            lr_schedule=str(data.get("lr_schedule", "constant")),
            warmup_steps=int(data.get("warmup_steps", 0)),
            eval_interval=int(data.get("eval_interval", 100)),
            eval_batches=int(data.get("eval_batches", 10)),
            log_interval=int(data.get("log_interval", 10)),
            checkpoint_interval=int(data.get("checkpoint_interval", 500)),
            checkpoint_dir=str(data.get("checkpoint_dir", "checkpoints")),
            log_path=str(data.get("log_path", "logs/metrics.jsonl")),
            device=str(data.get("device", "auto")),
        )
        config.validate()
        return config

    def validate(self) -> None:
        positive_ints = (
            "batch_size",
            "max_steps",
            "eval_interval",
            "eval_batches",
            "log_interval",
            "checkpoint_interval",
        )
        for name in positive_ints:
            if getattr(self, name) <= 0:
                raise ValueError(f"training.{name} must be positive")
        if self.learning_rate <= 0 or self.min_learning_rate < 0:
            raise ValueError("training learning rates must be non-negative")
        if self.weight_decay < 0:
            raise ValueError("training.weight_decay cannot be negative")
        if self.gradient_clip is not None and self.gradient_clip <= 0:
            raise ValueError("training.gradient_clip must be positive or null")
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("training.lr_schedule must be 'constant' or 'cosine'")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("training.warmup_steps must be in [0, max_steps)")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("training.device must be auto, cpu, cuda, or mps")


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete, serializable experiment definition."""

    name: str
    seed: int
    data: DataConfig
    tokenizer: TokenizerConfig
    model: ModelConfig
    training: TrainingConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        _unknown_keys(
            data,
            {"name", "seed", "data", "tokenizer", "model", "training"},
            "root",
        )
        return cls(
            name=str(data.get("name", "tinyllm")),
            seed=int(data.get("seed", 1337)),
            data=DataConfig.from_dict(dict(data.get("data", {}))),
            tokenizer=TokenizerConfig.from_dict(dict(data.get("tokenizer", {}))),
            model=ModelConfig.from_dict(dict(data.get("model", {}))),
            training=TrainingConfig.from_dict(dict(data.get("training", {}))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment file."""

    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Config file not found: {config_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    return ExperimentConfig.from_dict(payload)
