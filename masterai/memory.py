from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class MemoryStore:
    """Small local conversation memory store; it does not update model weights."""

    def __init__(self, database: str | Path = "~/.masterai/memory.sqlite3") -> None:
        self.path = Path(database).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )

    def _connect(self):
        return sqlite3.connect(self.path)

    def add(self, kind: str, content: str) -> None:
        if not content.strip():
            return
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO memories(kind, content, created_at) VALUES (?, ?, ?)",
                (kind, content.strip(), datetime.now(timezone.utc).isoformat()),
            )

    def recent(self, limit: int = 8) -> list[tuple[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT kind, content FROM memories ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return list(reversed(rows))
