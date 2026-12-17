from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def save_feedback(
    prompt: str,
    answer: str,
    *,
    rating: int,
    correction: str = "",
    path: str | Path = "data/feedback.jsonl",
) -> None:
    """Store human feedback for later curation; it never trains automatically."""
    if rating < 1 or rating > 5:
        raise ValueError("rating must be between 1 and 5")
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    item = {
        "prompt": prompt.strip(),
        "answer": answer.strip(),
        "rating": rating,
        "correction": correction.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def export_approved_examples(
    input_path: str | Path,
    output_path: str | Path,
    minimum_rating: int = 4,
) -> int:
    """Export corrected, highly rated feedback as valid SFT JSONL for manual review."""
    if not 1 <= minimum_rating <= 5:
        raise ValueError("minimum_rating must be between 1 and 5")
    source = Path(input_path).expanduser()
    target = Path(output_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Feedback file not found: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            correction = str(item.get("correction", "")).strip()
            prompt = str(item.get("prompt", "")).strip()
            if int(item.get("rating", 0)) < minimum_rating or not correction or not prompt:
                continue
            row = {"task": "chat", "prompt": prompt, "completion": correction}
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
