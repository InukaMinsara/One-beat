from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .data import iter_text_files

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _terms(text: str) -> list[str]:
    return [word.casefold() for word in _WORD.findall(text) if len(word) > 1]


class KnowledgeStore:
    """Small local lexical retrieval store for user-provided documents.

    It stores extracted text only. It does not send documents to a service or
    update model weights. Results must still be checked against their sources.
    """

    def __init__(self, database: str | Path = "~/.masterai/knowledge.sqlite3") -> None:
        self.path = Path(database).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    terms TEXT NOT NULL,
                    digest TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                )"""
            )
            db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def add_text(self, source: str, text: str, *, chunk_chars: int = 1400, overlap: int = 180) -> int:
        clean = text.replace("\x00", "").strip()
        if not clean:
            return 0
        chunk_chars = max(300, int(chunk_chars))
        overlap = max(0, min(int(overlap), chunk_chars // 2))
        step = chunk_chars - overlap
        count = 0
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            for start in range(0, len(clean), step):
                chunk = clean[start : start + chunk_chars].strip()
                if len(chunk) < 40:
                    continue
                digest = hashlib.sha256((source + "\n" + chunk).encode("utf-8")).hexdigest()
                cursor = db.execute(
                    """INSERT OR IGNORE INTO chunks(source, content, terms, digest, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (source, chunk, json.dumps(_terms(chunk), ensure_ascii=False), digest, now),
                )
                count += max(0, cursor.rowcount)
        return count

    def ingest_path(self, path: str | Path, *, max_bytes_per_file: int = 5_000_000) -> dict[str, int]:
        root = Path(path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Knowledge source does not exist: {root}")
        candidates = list(iter_text_files(root))
        if root.is_file() and not candidates:
            raise ValueError(f"Unsupported text file type: {root.suffix or '(no extension)'}")
        files = 0
        chunks = 0
        for file_path in candidates:
            if not file_path.is_file():
                continue
            try:
                with file_path.open("rb") as handle:
                    raw = handle.read(max_bytes_per_file + 1)
                if len(raw) > max_bytes_per_file:
                    raw = raw[:max_bytes_per_file]
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
            added = self.add_text(str(file_path), text)
            if added or text.strip():
                files += 1
                chunks += added
        return {"files": files, "new_chunks": chunks}

    def search(self, query: str, *, limit: int = 4) -> list[dict[str, str | float]]:
        query_terms = set(_terms(query))
        if not query_terms:
            return []
        with self._connect() as db:
            rows = db.execute("SELECT source, content, terms FROM chunks").fetchall()
        if not rows:
            return []
        documents = [(source, content, json.loads(terms)) for source, content, terms in rows]
        document_frequency: dict[str, int] = {}
        for _, _, terms in documents:
            for term in query_terms.intersection(set(terms)):
                document_frequency[term] = document_frequency.get(term, 0) + 1
        total = len(documents)
        scored = []
        for source, content, terms in documents:
            counts: dict[str, int] = {}
            for term in terms:
                if term in query_terms:
                    counts[term] = counts.get(term, 0) + 1
            score = 0.0
            for term, frequency in counts.items():
                df = document_frequency.get(term, 0)
                inverse = math.log(1.0 + (total - df + 0.5) / (df + 0.5))
                score += inverse * (frequency * 2.2) / (frequency + 1.2)
            if score > 0:
                scored.append({"source": source, "content": content, "score": score})
        scored.sort(key=lambda item: float(item["score"]), reverse=True)
        return scored[: max(1, min(int(limit), 10))]

    def sources(self) -> list[str]:
        with self._connect() as db:
            rows = db.execute("SELECT DISTINCT source FROM chunks ORDER BY source").fetchall()
        return [str(row[0]) for row in rows]

    def clear(self) -> int:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM chunks")
            return int(cursor.rowcount)
