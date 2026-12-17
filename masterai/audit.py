from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from masterai.data import iter_text_files


SINHALA = re.compile(r"[\u0D80-\u0DFF]")
LATIN = re.compile(r"[A-Za-z]")


def audit_corpus(\n    root: str | Path,\n    *,\n    max_file_bytes: int = 20_000_000,\n    exclude_paths=(),\n) -> dict:
    counts = Counter()
    hashes: dict[str, str] = {}
    duplicates = []
    total_bytes = 0
    sinhala_chars = 0
    latin_chars = 0
    other_chars = 0
    replacement_chars = 0
    largest = []
    for path in iter_text_files(root, exclude_paths=exclude_paths):
        try:
            raw = path.read_bytes()[:max_file_bytes]
        except OSError:
            counts["unreadable_files"] += 1
            continue
        if not raw.strip():
            counts["empty_files"] += 1
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hashes:
            duplicates.append({"file": str(path), "duplicate_of": hashes[digest]})
        else:
            hashes[digest] = str(path)
        text = raw.decode("utf-8", errors="replace")
        if "\ufffd" in text:
            replacement_chars += text.count("\ufffd")
        counts["files"] += 1
        counts[path.suffix.lower() or "(no extension)"] += 1
        total_bytes += len(raw)
        sinhala_chars += len(SINHALA.findall(text))
        latin_chars += len(LATIN.findall(text))
        other_chars += sum(not (char.isascii() or "\u0D80" <= char <= "\u0DFF") for char in text)
        largest.append({"file": str(path), "bytes": len(raw)})
    total_letters = sinhala_chars + latin_chars + other_chars
    report = {
        "root": str(Path(root).expanduser().resolve()),
        "files": counts["files"],
        "empty_files": counts["empty_files"],
        "unreadable_files": counts["unreadable_files"],
        "total_bytes_read": total_bytes,
        "duplicate_file_count": len(duplicates),
        "duplicates_preview": duplicates[:50],
        "approx_character_mix": {
            "sinhala_script_characters": sinhala_chars,
            "latin_characters": latin_chars,
            "other_non_ascii_characters": other_chars,
            "sinhala_share_of_counted_characters": (sinhala_chars / total_letters) if total_letters else 0.0,
        },
        "utf8_replacement_characters": replacement_chars,
        "extension_counts": {key: counts[key] for key in sorted(counts) if key.startswith(".") or key == "(no extension)"},
        "largest_files": sorted(largest, key=lambda item: item["bytes"], reverse=True)[:20],
        "notes": [
            "Character counts are rough indicators, not language identification.",
            "This tool does not verify dataset licences or remove duplicated content.",
            "Review duplicates and remove private, confidential, or restricted data before training.",
            "Keep held-out validation and benchmark files outside the pretraining folder.",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit MASTERAI UTF-8 text/code training data.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="corpus-audit.json")\n    parser.add_argument("--exclude", action="append", default=[], help="File or directory to exclude; repeat as needed")
    args = parser.parse_args()
    report = audit_corpus(args.data, exclude_paths=args.exclude)
    target = Path(args.output).expanduser()
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"duplicates_preview", "largest_files"}}, ensure_ascii=False, indent=2))
    print(f"Full audit: {target.resolve()}")


if __name__ == "__main__":
    main()
