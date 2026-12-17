from __future__ import annotations

import argparse
import json
import sys

from masterai.code_analysis import analyze_repository


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a static source inventory for a repository")
    parser.add_argument("repository", help="Path to a local source repository")
    parser.add_argument("--output", default=None, help="Optional JSON report output path")
    args = parser.parse_args()
    report = analyze_repository(args.repository)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["python_syntax_errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
