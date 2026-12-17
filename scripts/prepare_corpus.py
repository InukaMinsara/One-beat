from __future__ import annotations

import argparse
from pathlib import Path

from masterai.data import iter_text_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine text/code files into a UTF-8 corpus")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/corpus.txt")
    parser.add_argument("--max-bytes", type=int, default=500_000_000)
    args = parser.parse_args()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    count = 0
    with target.open("w", encoding="utf-8") as output:
        for path in iter_text_files(args.input):
            if written >= args.max_bytes:
                break
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if not text.strip():
                continue
            remaining = args.max_bytes - written
            text = text[:remaining]
            output.write("\n\n" + text + "\n")
            written += len(text.encode("utf-8"))
            count += 1
    print(f"Prepared {count} files, approximately {written:,} UTF-8 bytes at {target}")


if __name__ == "__main__":
    main()
