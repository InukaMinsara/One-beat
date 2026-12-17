from __future__ import annotations

import json
import math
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
        if not 8 <= self.max_seq_len <= 32768:
            raise ValueError("max_seq_len must be between 8 and 32768")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be a finite value in [0, 1)")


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
        if not isinstance(raw, dict):
            raise TypeError("Configuration root must be a JSON object.")
        model = ModelConfig(**raw.get("model", {}))
        training = TrainConfig(**raw.get("training", {}))
        model.validate()
        if training.batch_size < 1 or training.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1")
        if training.max_steps < 1 or training.learning_rate <= 0:
            raise ValueError("max_steps and learning_rate must be positive")
        if not math.isfinite(training.learning_rate) or not math.isfinite(training.min_learning_rate):
            raise ValueError("Learning rates must be finite numbers.")
        if not 0 <= training.min_learning_rate <= training.learning_rate:
            raise ValueError("min_learning_rate must be between zero and learning_rate")
        if training.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if training.eval_interval < 1 or training.save_interval < 1 or training.eval_batches < 1:
            raise ValueError("eval_interval, save_interval and eval_batches must be >= 1")
        if not math.isfinite(training.grad_clip) or training.grad_clip <= 0:
            raise ValueError("grad_clip must be a finite positive number")
        if not math.isfinite(training.weight_decay) or training.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if training.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if training.max_tokens < 2 * model.max_seq_len + 8:
            raise ValueError("max_tokens must cover train and validation sequences")
        if training.tokenizer_vocab_size < 300:
            raise ValueError("tokenizer_vocab_size must be >= 300")
        if training.tokenizer_max_bytes < 1024:
            raise ValueError("tokenizer_max_bytes must be >= 1024")
        return cls(model=model, training=training)

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        with Path(path).expanduser().open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return {"model": asdict(self.model), "training": asdict(self.training)}

    def save(self, path: str | Path) -> None:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
