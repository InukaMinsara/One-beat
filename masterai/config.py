from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    max_seq_len: int = 2048
    dropout: float = 0.05
    gradient_checkpointing: bool = True

    def validate(self) -> None:
        if self.vocab_size < 259:
            raise ValueError("vocab_size must be at least 259")
        if self.d_model <= 0 or self.n_layers <= 0:
            raise ValueError("d_model and n_layers must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("Attention head counts must be positive")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("Head dimension must be even for rotary embeddings")
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len must be at least 8")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class TrainConfig:
    batch_size: int = 2
    grad_accum_steps: int = 16
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 100
    max_steps: int = 3000
    eval_interval: int = 100
    eval_batches: int = 30
    save_interval: int = 100
    grad_clip: float = 1.0
    num_workers: int = 2
    max_tokens: int = 20_000_000
    tokenizer_vocab_size: int = 8192
    tokenizer_max_bytes: int = 50_000_000
    seed: int = 42


@dataclass
class AppConfig:
    model: ModelConfig
    training: TrainConfig

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        model = ModelConfig(**raw.get("model", {}))
        training = TrainConfig(**raw.get("training", {}))
        model.validate()
        if training.batch_size < 1 or training.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1")
        if training.max_steps < 1 or training.learning_rate <= 0:
            raise ValueError("max_steps and learning_rate must be positive")
        if training.eval_interval < 1 or training.save_interval < 1:
            raise ValueError("eval_interval and save_interval must be >= 1")
        if training.max_tokens < 2 * model.max_seq_len + 8:
            raise ValueError("max_tokens must cover train and validation sequences")
        if training.tokenizer_vocab_size < 300:
            raise ValueError("tokenizer_vocab_size must be >= 300")
        return cls(model=model, training=training)

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return {"model": asdict(self.model), "training": asdict(self.training)}

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
