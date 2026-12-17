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
    """Store human-reviewed feedback for later curation; never trains automatically."""
    if rating < 1 or rating > 5:
        raise ValueError("rating must be between 1 and 5")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    item = {
        "prompt": prompt,
        "answer": answer,
        "rating": rating,
        "correction": correction,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def export_approved_examples(
    input_path: str | Path,
    output_path: str | Path,
    minimum_rating: int = 4,
) -> int:
    """Export high-rated corrected examples for manual inspection before training."""
    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            correction = str(item.get("correction", "")).strip()
            if int(item.get("rating", 0)) < minimum_rating or not correction:
                continue
            writer.write(f"[USER]\n{item.get('prompt', '')}\n[ASSISTANT]\n{correction}\n")
            count += 1
    return count
