from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Any

SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}
CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".h", ".cpp",
    ".hpp", ".rs", ".go", ".cs", ".php", ".rb", ".swift", ".kt", ".sql",
}


def analyze_python_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    source = file_path.read_text(encoding="utf-8", errors="replace")
    result: dict[str, Any] = {
        "path": str(file_path),
        "lines": len(source.splitlines()),
        "functions": 0,
        "classes": 0,
        "imports": [],
        "syntax_error": None,
    }
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError as error:
        result["syntax_error"] = {
            "line": error.lineno,
            "column": error.offset,
            "message": error.msg,
        }
        return result

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result["functions"] += 1
        elif isinstance(node, ast.ClassDef):
            result["classes"] += 1
        elif isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    result["imports"] = sorted(imports)
    return result


def analyze_repository(root: str | Path) -> dict[str, Any]:
    base = Path(root).resolve()
    if not base.exists() or not base.is_dir():
        raise NotADirectoryError(f"Repository directory not found: {base}")

    counts: Counter[str] = Counter()
    files: list[str] = []
    python_reports: list[dict[str, Any]] = []
    total_bytes = 0
    todo_count = 0

    for path in sorted(base.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(base).parts):
            continue
        extension = path.suffix.lower()
        if extension not in CODE_EXTENSIONS:
            continue
        try:
            size = path.stat().st_size
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        relative = str(path.relative_to(base))
        files.append(relative)
        counts[extension or "(no extension)"] += 1
        total_bytes += size
        todo_count += source.count("TODO") + source.count("FIXME")
        if extension == ".py":
            report = analyze_python_file(path)
            report["path"] = relative
            python_reports.append(report)

    errors = [
        {"path": item["path"], **item["syntax_error"]}
        for item in python_reports
        if item["syntax_error"] is not None
    ]
    return {
        "repository": str(base),
        "code_file_count": len(files),
        "total_source_bytes": total_bytes,
        "extension_counts": dict(sorted(counts.items())),
        "todo_fixme_markers": todo_count,
        "python_file_count": len(python_reports),
        "python_functions": sum(item["functions"] for item in python_reports),
        "python_classes": sum(item["classes"] for item in python_reports),
        "python_syntax_errors": errors,
        "files": files,
    }
