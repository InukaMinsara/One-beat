from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .chat import load_model
from .instruction_data import render_instruction_record


def normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    from collections import Counter
    predicted_counts, expected_counts = Counter(predicted), Counter(expected)
    overlap = sum((predicted_counts & expected_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def evaluate_instructions(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    max_new_tokens: int = 128,
    limit: int | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(str(checkpoint_path), device)
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark JSONL not found: {path}")
    totals: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0, "exact": 0, "f1": 0})
    examples = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if limit is not None and len(examples) >= limit:
                break
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error
            if not isinstance(record, dict):
                continue
            pair = render_instruction_record(record)
            if pair is None:
                continue
            prompt, reference = pair
            encoded = tokenizer.encode(prompt, add_bos=True)
            if len(encoded) > model.config.max_seq_len:
                encoded = [tokenizer.bos_id] + encoded[-(model.config.max_seq_len - 1):]
            input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
            generated = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_k=1,
                top_p=1.0,
                repetition_penalty=1.0,
                eos_token_id=tokenizer.eos_id,
            )[0].tolist()[len(encoded):]
            prediction = tokenizer.decode(generated).strip()
            task = str(record.get("task", "chat")).strip().lower() or "chat"
            score = token_f1(prediction, reference)
            bucket = totals[task]
            bucket["count"] += 1
            bucket["exact"] += float(normalize_answer(prediction) == normalize_answer(reference))
            bucket["f1"] += score
            examples.append({
                "task": task,
                "prediction": prediction,
                "reference": reference,
                "exact_match": normalize_answer(prediction) == normalize_answer(reference),
                "token_f1": score,
            })
    if not examples:
        raise ValueError("No valid prompt/reference pairs found in benchmark JSONL.")
    per_task = {
        task: {
            "examples": int(values["count"]),
            "exact_match": values["exact"] / values["count"],
            "token_f1": values["f1"] / values["count"],
        }
        for task, values in sorted(totals.items())
    }
    count = len(examples)
    return {
        "checkpoint": str(Path(checkpoint_path)),
        "dataset": str(path),
        "examples": count,
        "exact_match": sum(item["exact_match"] for item in examples) / count,
        "token_f1": sum(item["token_f1"] for item in examples) / count,
        "per_task": per_task,
        "examples_preview": examples[:20],
        "warning": "Automatic text metrics are approximate; review answers, especially math and code, with task-specific tests.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a held-out instruction benchmark for MASTERAI.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Held-out JSONL with prompts and reference answers")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="benchmark-results.json")
    args = parser.parse_args()
    report = evaluate_instructions(
        args.checkpoint, args.data, max_new_tokens=args.max_new_tokens, limit=args.limit
    )
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples_preview"}, ensure_ascii=False, indent=2))
    print(f"Full report: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
