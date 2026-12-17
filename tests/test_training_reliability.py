from pathlib import Path

import pytest

from masterai.audit import audit_corpus
from masterai.config import AppConfig
from masterai.data import iter_text_files
from masterai.train import learning_rate_at


def test_directory_exclusions_remove_nested_validation_and_sft_files(tmp_path):
    corpus = tmp_path / "corpus"
    validation = corpus / "validation"
    sft = corpus / "instructions"
    validation.mkdir(parents=True)
    sft.mkdir(parents=True)
    (corpus / "train.txt").write_text("training text " * 50, encoding="utf-8")
    (validation / "heldout.txt").write_text("validation " * 50, encoding="utf-8")
    (sft / "sft.jsonl").write_text('{"prompt":"x","completion":"y"}\n', encoding="utf-8")

    files = list(iter_text_files(corpus, exclude_paths=[validation, sft]))
    assert [path.name for path in files] == ["train.txt"]


def test_audit_respects_directory_exclusions(tmp_path):
    corpus = tmp_path / "data"
    heldout = corpus / "heldout"
    heldout.mkdir(parents=True)
    (corpus / "train.txt").write_text("සිංහල English " * 20, encoding="utf-8")
    (heldout / "eval.txt").write_text("this should not count " * 20, encoding="utf-8")
    report = audit_corpus(corpus, exclude_paths=[heldout])
    assert report["files"] == 1
    assert report["approx_character_mix"]["sinhala_script_characters"] > 0


def test_training_config_rejects_invalid_learning_rate_range():
    with pytest.raises(ValueError, match="min_learning_rate"):
        AppConfig.from_dict({
            "model": {"vocab_size": 300, "d_model": 64, "n_layers": 1,
                      "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 32},
            "training": {"min_learning_rate": 0.2, "learning_rate": 0.1},
        })


def test_learning_rate_schedule_warmup_and_decay():
    cfg = AppConfig.from_dict({
        "model": {"vocab_size": 300, "d_model": 64, "n_layers": 1,
                  "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 32},
        "training": {
            "max_tokens": 1000, "tokenizer_vocab_size": 300,
            "learning_rate": 0.1, "min_learning_rate": 0.01,
            "warmup_steps": 2, "max_steps": 10,
        },
    }).training
    assert learning_rate_at(0, cfg) == pytest.approx(0.05)
    assert learning_rate_at(1, cfg) == pytest.approx(0.1)
    assert learning_rate_at(10, cfg) == pytest.approx(0.01)
