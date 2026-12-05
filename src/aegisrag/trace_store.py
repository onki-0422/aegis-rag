"""Scoped, append-only SQLite storage for sanitized actual trace events."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from aegisrag.knowledge import AccessScope

_SCHEMA = """
CREATE TABLE traces (
    id TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    workspace_id TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'finished', 'failed')),
    truncated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX traces_scope ON traces (principal, workspace_id, kb_id);
CREATE TABLE trace_events (
    trace_id TEXT NOT NULL REFERENCES traces(id),
    sequence INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (trace_id, sequence)
);
"""


class TraceCapacityError(Exception):
    """The local store needs operator-managed capacity before another trace."""


class TraceStore:
    """No automatic deletion; at most 100 retained traces per KB."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        with self._transaction(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("unsupported trace store schema")
                for statement in _SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
                db.execute("PRAGMA user_version = 1")
            elif version != 1 or not {"traces", "trace_events"} <= {
                    row[0] for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'")}:
                raise ValueError("unsupported trace store schema")

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def count(self) -> int:
        with self._transaction() as db:
            return db.execute("SELECT COUNT(*) FROM traces").fetchone()[0]

    def create(self, scope: AccessScope, trace_id: str) -> None:
        with self._transaction(write=True) as db:
            count = db.execute("SELECT COUNT(*) FROM traces WHERE kb_id = ?", (scope.kb_id,)).fetchone()[0]
            if count >= 100:
                raise TraceCapacityError
            db.execute("""INSERT INTO traces
                (id, principal, workspace_id, kb_id, status, created_at)
                VALUES (?, ?, ?, ?, 'running', ?)""",
                       (trace_id, scope.principal, scope.workspace_id, scope.kb_id,
                        datetime.now(UTC).isoformat()))

    def append(self, trace_id: str, event: dict) -> None:
        if event["trace_id"] != trace_id:
            raise ValueError("trace identity mismatch")
        with self._transaction(write=True) as db:
            db.execute("INSERT INTO trace_events VALUES (?, ?, ?)",
                       (trace_id, event["sequence"], json.dumps(event, separators=(",", ":"))))

    def finish(self, trace_id: str, status: str, *, truncated: bool) -> None:
        if status not in {"finished", "failed"}:
            raise ValueError("invalid trace status")
        with self._transaction(write=True) as db:
            db.execute("""UPDATE traces SET status = ?, truncated = ?
                WHERE id = ? AND status = 'running'""",
                       (status, int(truncated), trace_id))

    def read(self, scope: AccessScope, trace_id: str) -> dict | None:
        with self._transaction() as db:
            row = db.execute("""SELECT status, created_at, truncated FROM traces
                WHERE id = ? AND principal = ? AND workspace_id = ? AND kb_id = ?""",
                             (trace_id, scope.principal, scope.workspace_id, scope.kb_id)).fetchone()
            if row is None:
                return None
            events = [json.loads(item[0]) for item in db.execute(
                "SELECT payload FROM trace_events WHERE trace_id = ? ORDER BY sequence", (trace_id,))]
        return {"schema_version": 1, "trace_id": trace_id, "status": row["status"],
                "created_at": row["created_at"], "truncated": bool(row["truncated"]),
                "events": events}
