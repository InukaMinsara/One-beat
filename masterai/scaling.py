from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any

from .config import ModelConfig


@dataclass(frozen=True)
class ScaleProfile:
    name: str
    label: str
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    max_seq_len: int
    vocab_size: int = 8192
    dropout: float = 0.0

    def model_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            max_seq_len=self.max_seq_len,
            dropout=self.dropout,
            gradient_checkpointing=True,
        )


# These are architecture blueprints, not promises that one GPU can train them.
PROFILES: dict[str, ScaleProfile] = {
    "t4": ScaleProfile("t4", "T4 research baseline", 384, 8, 6, 2, 2048),
    "120m": ScaleProfile("120m", "Approx. 120M parameters", 768, 18, 12, 4, 4096),
    "360m": ScaleProfile("360m", "Approx. 360M parameters", 1024, 32, 16, 4, 4096),
    "1b": ScaleProfile("1b", "Approx. 1.08B parameters", 2048, 24, 16, 4, 4096),
    "3b": ScaleProfile("3b", "Approx. 3.06B parameters", 2560, 44, 20, 5, 4096),
    "7b": ScaleProfile("7b", "Approx. 7.09B parameters", 4096, 40, 32, 8, 4096),
}


def estimate_parameter_count(config: ModelConfig) -> int:
    """Exact parameter count for MASTERAI's current tied-embedding dense decoder."""
    config.validate()
    dim = config.d_model
    head_dim = dim // config.n_heads
    hidden = int((8 * dim) / 3)
    hidden = ((hidden + 63) // 64) * 64

    embedding = config.vocab_size * dim
    attention_per_layer = (
        2 * dim * dim
        + 2 * dim * config.n_kv_heads * head_dim
    )
    mlp_per_layer = 3 * dim * hidden
    norms_per_layer = 2 * dim
    final_norm = dim
    return int(
        embedding
        + config.n_layers * (
            attention_per_layer + mlp_per_layer + norms_per_layer
        )
        + final_norm
    )


def estimate_resources(config: ModelConfig) -> dict[str, Any]:
    parameters = estimate_parameter_count(config)
    gib = 1024**3
    return {
        "parameters": parameters,
        "parameters_millions": parameters / 1_000_000,
        "inference_weights_fp16_gib": parameters * 2 / gib,
        "inference_weights_fp32_gib": parameters * 4 / gib,
        "adamw_training_state_floor_fp32_gib": parameters * 16 / gib,
        "rough_training_tokens_at_20_per_parameter": parameters * 20,
        "model_config": asdict(config),
        "caveats": [
            "Memory numbers are weight/state estimates, not total GPU memory requirements.",
            "Training needs additional activation, attention, temporary and allocator memory.",
            "The 16-byte AdamW estimate is a lower-bound model-state estimate for FP32 parameters, gradients and two FP32 moments; it excludes activations and fragmentation.",
            "The 20 tokens/parameter figure is a rough large-scale data-planning heuristic, not a mandatory law or a quality guarantee.",
            "The current trainer is single-process/single-device; large profiles require a sharded distributed trainer before attempting multi-GPU training.",
            "The Kaggle T4 preset is for experiments, not for training the 120M–7B profiles.",
        ],
    }


def get_profile(name: str) -> ScaleProfile:
    try:
        return PROFILES[name.lower()]
    except KeyError as error:
        raise ValueError(
            f"Unknown profile {name!r}. Choose one of: {', '.join(PROFILES)}"
        ) from error


def profile_report(name: str) -> dict[str, Any]:
    profile = get_profile(name)
    report = estimate_resources(profile.model_config())
    return {
        "profile": profile.name,
        "label": profile.label,
        **report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate MASTERAI model scale and hardware/data requirements."
    )
    parser.add_argument("--profile", choices=sorted(PROFILES), default="t4")
    parser.add_argument("--all", action="store_true", help="Show every architecture profile")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    names = sorted(PROFILES) if args.all else [args.profile]
    reports = [profile_report(name) for name in names]
    if args.json:
        print(json.dumps(reports if args.all else reports[0], indent=2))
        return

    print("MASTERAI architecture scale estimates")
    print("-" * 82)
    print(f"{'Profile':<12}{'Parameters':>16}{'FP16 weights':>18}{'AdamW state floor':>22}")
    for report in reports:
        print(
            f"{report['profile']:<12}"
            f"{report['parameters_millions']:>13,.1f}M"
            f"{report['inference_weights_fp16_gib']:>15.2f} GiB"
            f"{report['adamw_training_state_floor_fp32_gib']:>18.2f} GiB"
        )
    print("\nImportant: training-state figures exclude activations and other GPU overhead.")
    print("Profiles above T4 are blueprints only; distributed sharded training is not yet implemented.")


if __name__ == "__main__":
    main()
