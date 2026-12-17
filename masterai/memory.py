from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class MemoryStore:
    """Persistent, session-aware conversation history and explicit user facts.

    Memory is stored locally in SQLite. It does not modify model weights.
    """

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
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(memories)").fetchall()
            }
            if "session_id" not in columns:
                connection.execute(
                    "ALTER TABLE memories ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'"
                )
            if "importance" not in columns:
                connection.execute(
                    "ALTER TABLE memories ADD COLUMN importance INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_session_id ON memories(session_id, id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind, importance)"
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def add(
        self,
        kind: str,
        content: str,
        *,
        session_id: str = "default",
        importance: int = 0,
    ) -> None:
        clean = content.strip()
        if not clean:
            return
        if len(clean) > 20_000:
            clean = clean[-20_000:]
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO memories(kind, content, created_at, session_id, importance)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    kind.strip() or "note",
                    clean,
                    datetime.now(timezone.utc).isoformat(),
                    session_id,
                    max(0, min(10, int(importance))),
                ),
            )

    def add_fact(self, content: str, *, session_id: str = "default") -> None:
        self.add("fact", content, session_id=session_id, importance=5)

    def recent(
        self,
        limit: int = 8,
        *,
        session_id: str | None = "default",
    ) -> list[tuple[str, str]]:
        safe_limit = max(1, min(int(limit), 100))
        with self._connect() as connection:
            if session_id is None:
                rows = connection.execute(
                    "SELECT kind, content FROM memories ORDER BY id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT kind, content FROM memories
                       WHERE session_id = ? ORDER BY id DESC LIMIT ?""",
                    (session_id, safe_limit),
                ).fetchall()
        return list(reversed(rows))

    def facts(self, *, session_id: str = "default", limit: int = 30) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT content FROM memories
                   WHERE session_id = ? AND kind = 'fact'
                   ORDER BY importance DESC, id DESC LIMIT ?""",
                (session_id, max(1, min(int(limit), 200))),
            ).fetchall()
        return [row[0] for row in rows]

    def search(
        self,
        query: str,
        *,
        session_id: str | None = "default",
        limit: int = 10,
    ) -> list[tuple[str, str]]:
        term = query.strip()
        if not term:
            return []
        with self._connect() as connection:
            if session_id is None:
                rows = connection.execute(
                    """SELECT kind, content FROM memories
                       WHERE content LIKE ? ORDER BY importance DESC, id DESC LIMIT ?""",
                    (f"%{term}%", max(1, min(int(limit), 100))),
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT kind, content FROM memories
                       WHERE session_id = ? AND content LIKE ?
                       ORDER BY importance DESC, id DESC LIMIT ?""",
                    (session_id, f"%{term}%", max(1, min(int(limit), 100))),
                ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def forget(self, query: str, *, session_id: str = "default") -> int:
        term = query.strip()
        if not term:
            return 0
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE session_id = ? AND content LIKE ?",
                (session_id, f"%{term}%"),
            )
            return int(cursor.rowcount)

    def clear_session(self, *, session_id: str = "default") -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE session_id = ?", (session_id,)
            )
            return int(cursor.rowcount)
