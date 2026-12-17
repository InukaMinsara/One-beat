import json

import pytest

from masterai.benchmark import normalize_answer, token_f1
from masterai.feedback import export_approved_examples, save_feedback
from masterai.instruction_data import InstructionDataset
from masterai.knowledge import KnowledgeStore
from masterai.tokenizer import ByteTokenizer
from masterai.tools import safe_calculate


def test_safe_calculator_handles_arithmetic_and_rejects_code():
    assert safe_calculate("(25 + 5) * 2") == 60
    assert safe_calculate("2 ** 3 + 1") == 9
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo unsafe')")
    with pytest.raises(ValueError):
        safe_calculate("1 / 0")


def test_local_knowledge_ingest_search_and_clear(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    text = (
        "MASTERAI training uses a byte-level BPE tokenizer. "
        "The tokenizer is trained from the user's own licensed corpus. "
        "Training checkpoints are saved so the process can resume."
    ) * 8
    added = store.add_text("training-notes.txt", text, chunk_chars=350, overlap=50)
    assert added > 0
    results = store.search("byte-level BPE tokenizer corpus", limit=3)
    assert results
    assert "training-notes.txt" == results[0]["source"]
    assert store.sources() == ["training-notes.txt"]
    assert store.clear() == added
    assert store.search("tokenizer") == []


def test_knowledge_ingest_rejects_missing_path(tmp_path):
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    with pytest.raises(FileNotFoundError):
        store.ingest_path(tmp_path / "missing")


def test_feedback_exports_valid_curated_sft_jsonl(tmp_path):
    feedback_path = tmp_path / "feedback.jsonl"
    output_path = tmp_path / "approved.jsonl"
    save_feedback("Explain variables", "A rough answer", rating=5,
                  correction="A variable stores a value.", path=feedback_path)
    save_feedback("Explain loops", "Wrong answer", rating=2,
                  correction="A loop repeats instructions.", path=feedback_path)
    assert export_approved_examples(feedback_path, output_path) == 1
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert rows == [{
        "task": "chat",
        "prompt": "Explain variables",
        "completion": "A variable stores a value.",
    }]
    dataset = InstructionDataset(output_path, tokenizer=ByteTokenizer(), max_seq_len=128)
    assert len(dataset) == 1


def test_benchmark_text_metrics():
    assert normalize_answer("  Hello\n WORLD ") == "hello world"
    assert token_f1("red green blue", "green blue red") == pytest.approx(1.0)
    assert token_f1("nothing matches", "different words") == 0.0
