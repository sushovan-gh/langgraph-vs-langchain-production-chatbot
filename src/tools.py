"""The two side-effecting tools: document search and the ticket database.

Why the ticket store is plain sqlite3 with an `action_id` column: writes are the dangerous
part of the assistant. Making each write idempotent by a key that was decided (and
checkpointed) before the human approved it means a crash-and-resume or a node retry can
never create the same ticket twice.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma

from src.state import ProposedAction, RetrievedDoc


class DocSearch:
    """Top-k similarity search that returns plain dicts the checkpointer can serialise."""

    def __init__(self, store: Chroma, top_k: int) -> None:
        self.store = store
        self.top_k = top_k

    def search(self, query: str) -> list[RetrievedDoc]:
        hits = self.store.similarity_search_with_score(query, k=self.top_k)
        return [
            RetrievedDoc(
                source=str(doc.metadata.get("source", "?")),
                section=str(doc.metadata.get("section", "")),
                content=doc.page_content,
                score=round(1.0 - float(distance), 4),
            )
            for doc, distance in hits
        ]


class TicketStore:
    """SQLite-backed tickets plus a log of applied actions for idempotency."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS applied_actions (
                    action_id TEXT PRIMARY KEY,
                    ticket_id INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                """
            )

    def apply(self, action: ProposedAction) -> dict[str, Any]:
        """Execute an approved action exactly once and return what happened."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock, self._conn:
            prior = self._conn.execute(
                "SELECT ticket_id FROM applied_actions WHERE action_id = ?", (action["action_id"],)
            ).fetchone()
            if prior:
                return {"ticket_id": prior["ticket_id"], "kind": action["kind"], "duplicate": True}
            if action["kind"] == "create_ticket":
                cur = self._conn.execute(
                    "INSERT INTO tickets (title, description, priority, status, created_at, updated_at)"
                    " VALUES (?, ?, ?, 'open', ?, ?)",
                    (action["title"], action["description"], action["priority"], now, now),
                )
                ticket_id = int(cur.lastrowid or 0)
            else:
                ticket_id = int(action["ticket_id"])
                if not self._conn.execute(
                    "SELECT 1 FROM tickets WHERE id = ?", (ticket_id,)
                ).fetchone():
                    raise LookupError(f"ticket #{ticket_id} does not exist")
                changes = action.get("changes", {})
                for column in ("status", "priority"):
                    if column in changes:
                        self._conn.execute(
                            f"UPDATE tickets SET {column} = ?, updated_at = ? WHERE id = ?",
                            (changes[column], now, ticket_id),
                        )
            self._conn.execute(
                "INSERT INTO applied_actions VALUES (?, ?, ?, ?)",
                (action["action_id"], ticket_id, action["kind"], now),
            )
        return {"ticket_id": ticket_id, "kind": action["kind"], "duplicate": False}

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0])

    def get(self, ticket_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        self._conn.close()
