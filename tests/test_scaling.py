import pytest
import torch

from masterai.config import ModelConfig
from masterai.model import MasterAIModel
from masterai.scaling import PROFILES, estimate_parameter_count, estimate_resources, profile_report


def test_parameter_estimator_matches_actual_tied_weight_model():
    config = ModelConfig(
        vocab_size=300,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        dropout=0.0,
        gradient_checkpointing=False,
    )
    model = MasterAIModel(config)
    actual = sum(parameter.numel() for parameter in model.parameters())
    assert estimate_parameter_count(config) == actual


def test_scale_profiles_are_valid_and_monotonically_larger():
    counts = []
    for profile in PROFILES.values():
        config = profile.model_config()
        config.validate()
        counts.append(estimate_parameter_count(config))
    assert counts == sorted(counts)
    assert counts[-1] > 7_000_000_000


def test_resource_estimates_are_well_formed():
    report = profile_report("7b")
    assert report["parameters"] > 7_000_000_000
    assert report["inference_weights_fp16_gib"] == pytest.approx(report["inference_weights_fp32_gib"] / 2)
    assert report["adamw_training_state_floor_fp32_gib"] > report["inference_weights_fp16_gib"]
    assert any("single-process/single-device" in note for note in report["caveats"])


def test_unknown_profile_has_actionable_error():
    with pytest.raises(ValueError, match="Unknown profile"):
        profile_report("900b")
