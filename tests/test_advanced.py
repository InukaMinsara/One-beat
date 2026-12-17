import json

import torch

from masterai.config import ModelConfig
from masterai.instruction_data import InstructionDataset, make_sft_collate
from masterai.memory import MemoryStore
from masterai.model import MasterAIModel
from masterai.tokenizer import ByteTokenizer


def small_config():
    return ModelConfig(
        vocab_size=259,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=64,
        dropout=0.0,
        gradient_checkpointing=False,
    )


def test_kv_cache_matches_full_forward_for_next_token():
    torch.manual_seed(7)
    model = MasterAIModel(small_config()).eval()
    prefix = torch.randint(0, 256, (1, 7))
    next_token = torch.randint(0, 256, (1, 1))
    full_logits, _ = model(torch.cat((prefix, next_token), dim=1))
    _, cache = model.forward_with_cache(prefix)
    cached_logits, _ = model.forward_with_cache(next_token, cache)
    torch.testing.assert_close(
        cached_logits[:, -1, :],
        full_logits[:, -1, :],
        rtol=1e-4,
        atol=1e-5,
    )


def test_session_memory_search_forget_and_clear(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.add("user", "I am learning Python", session_id="first")
    store.add_fact("Prefers Sinhala explanations", session_id="first")
    store.add("user", "Different session content", session_id="second")

    assert len(store.recent(session_id="first")) == 2
    assert store.facts(session_id="first") == ["Prefers Sinhala explanations"]
    assert store.search("Python", session_id="first")
    assert not store.search("Python", session_id="second")
    assert store.forget("Python", session_id="first") == 1
    assert store.clear_session(session_id="first") == 1
    assert store.recent(session_id="first") == []
    assert store.recent(session_id="second") == [("user", "Different session content")]


def test_instruction_dataset_masks_prompt_and_batches(tmp_path):
    path = tmp_path / "instructions.jsonl"
    rows = [
        {"instruction": "Say hello", "output": "Hello there", "task": "chat"},
        {"prompt": "What is 2+2?", "completion": "4", "task": "math"},
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    dataset = InstructionDataset(
        path,
        tokenizer=ByteTokenizer(),
        max_seq_len=64,
    )
    assert len(dataset) == 2
    inputs, targets = dataset[0]
    assert inputs.shape == targets.shape
    assert bool((targets == -100).any())
    assert bool((targets != -100).any())

    collate = make_sft_collate(ByteTokenizer().pad_id)
    batch_inputs, batch_targets = collate([dataset[0], dataset[1]])
    assert batch_inputs.shape == batch_targets.shape
    assert batch_inputs.ndim == 2
    assert bool((batch_targets == -100).any())


def test_bpe_tokenizer_trains_and_round_trips_unicode(tmp_path):
    import pytest

    pytest.importorskip("tokenizers")
    from masterai.tokenizer import BPETokenizer

    corpus = tmp_path / "corpus.txt"
    text = ("Sinhala සිංහල English தமிழ் 中文 العربية Python code.\n" * 200)
    corpus.write_text(text, encoding="utf-8")
    tokenizer = BPETokenizer.train_from_directory(
        tmp_path,
        vocab_size=400,
        min_frequency=2,
        max_training_bytes=100_000,
    )
    encoded = tokenizer.encode("සිංහල Python", add_bos=True, add_eos=True)
    assert encoded[0] == tokenizer.bos_id
    assert encoded[-1] == tokenizer.eos_id
    assert tokenizer.decode(encoded) == "සිංහල Python"
    saved = tmp_path / "tokenizer.json"
    tokenizer.save(saved)
    loaded = BPETokenizer.load(saved)
    assert loaded.decode(loaded.encode("தமிழ்")) == "தமிழ்"
