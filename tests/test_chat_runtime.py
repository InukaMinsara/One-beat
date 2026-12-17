from types import SimpleNamespace

import torch

from masterai import chat
from masterai.config import ModelConfig


def test_load_model_loads_matching_tokenizer_and_checkpoint(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.touch()
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    config = ModelConfig(
        vocab_size=300,
        d_model=8,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        max_seq_len=8,
        dropout=0.0,
        gradient_checkpointing=False,
    )
    checkpoint = {"model_config": config.__dict__, "model_state": {"weights": "test"}}
    loaded = {}

    class FakeModel:
        def __init__(self, received_config):
            assert received_config.vocab_size == config.vocab_size

        def to(self, device):
            return self

        def load_state_dict(self, state):
            loaded["state"] = state

        def eval(self):
            loaded["eval"] = True
            return self

    tokenizer = SimpleNamespace(vocab_size=config.vocab_size)
    monkeypatch.setattr(chat.torch, "load", lambda *args, **kwargs: checkpoint)
    monkeypatch.setattr(chat, "MasterAIModel", FakeModel)
    monkeypatch.setattr(
        chat, "load_tokenizer",
        lambda path: (loaded.update({"tokenizer_path": path}), tokenizer)[1],
    )

    model, actual_tokenizer = chat.load_model(str(checkpoint_path), torch.device("cpu"))

    assert isinstance(model, FakeModel)
    assert actual_tokenizer is tokenizer
    assert loaded["tokenizer_path"] == checkpoint_path.parent / "tokenizer.json"
    assert loaded["state"] == checkpoint["model_state"]
    assert loaded["eval"] is True
