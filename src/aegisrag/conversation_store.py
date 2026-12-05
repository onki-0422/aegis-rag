"""Bounded local conversation state with optimistic cross-process commits."""

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import time_ns
from uuid import uuid4

from aegisrag.conversation_state import ConversationState
from aegisrag.retrieval.lexical import Hit

SessionKey = tuple[str, ...]


@dataclass(frozen=True)
class Exchange:
    question: str
    reply: str
    citations: tuple[Hit, ...]
    state: ConversationState = field(default_factory=ConversationState)

    def __post_init__(self):
        if (not isinstance(self.question, str) or not 0 < len(self.question) <= 512
                or not isinstance(self.reply, str) or not 0 < len(self.reply) <= 800
                or not isinstance(self.citations, tuple) or len(self.citations) > 4
                or any(not isinstance(hit, Hit) for hit in self.citations)
                or not isinstance(self.state, ConversationState)):
            raise ValueError("invalid conversation exchange")


def _key(key: SessionKey) -> str:
    if not key or any(not isinstance(part, str) or not part.strip() for part in key):
        raise ValueError("invalid conversation scope")
    encoded = json.dumps(key, ensure_ascii=False)
    if len(encoded) > 2048:
        raise ValueError("conversation scope exceeds limit")
    return encoded


class ConversationStore:
    """SQLite stores bounded text and source identities, with no inference-time lock."""

    def __init__(self, path: Path, *, capacity: int = 256):
        if type(capacity) is not int or not 1 <= capacity <= 4096:
            raise ValueError("invalid conversation capacity")
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        with self._connection(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("unsupported conversation store")
                db.execute("""
                    CREATE TABLE conversations (
                        scope TEXT PRIMARY KEY, revision TEXT NOT NULL,
                        exchanges TEXT NOT NULL, touched INTEGER NOT NULL
                    )
                """)
                db.execute("PRAGMA user_version = 1")
            elif version != 1 or not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversations'").fetchone():
                raise ValueError("unsupported conversation store")
            self._prune(db)

    @contextmanager
    def _connection(self, *, write=False):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.execute("PRAGMA busy_timeout = 5000")
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db

    def _prune(self, db):
        db.execute("""
            DELETE FROM conversations WHERE scope IN (
                SELECT scope FROM conversations
                ORDER BY touched DESC, scope LIMIT -1 OFFSET ?
            )
        """, (self.capacity,))

    def load(self, key: SessionKey, index) -> tuple[str, tuple[Exchange, ...]]:
        scope = _key(key)
        with self._connection(write=True) as db:
            db.execute("""
                INSERT INTO conversations VALUES (?, ?, '[]', ?)
                ON CONFLICT(scope) DO UPDATE SET touched=excluded.touched
            """, (scope, uuid4().hex, time_ns()))
            row = db.execute("""
                SELECT revision, CASE WHEN length(exchanges) <= 32768 THEN exchanges END
                FROM conversations WHERE scope = ?
            """, (scope,)).fetchone()
            self._prune(db)
        revision, payload = row
        if payload is None:
            raise ValueError("stored conversation exceeds limit")
        entries = json.loads(payload)
        if not isinstance(entries, list) or len(entries) > 3:
            raise ValueError("invalid stored conversation")
        canonical = {chunk.id: chunk for chunk in getattr(index, "chunks", ())}
        restored = []
        for entry in entries:
            if (not isinstance(entry, dict) or set(entry) not in (
                    {"question", "reply", "sources"}, {"question", "reply", "sources", "state"})
                    or not isinstance(entry["question"], str) or not 0 < len(entry["question"]) <= 512
                    or not isinstance(entry["reply"], str) or not 0 < len(entry["reply"]) <= 800
                    or not isinstance(entry["sources"], list) or len(entry["sources"]) > 4):
                raise ValueError("invalid stored exchange")
            hits = []
            for identity in entry["sources"]:
                if not isinstance(identity, list) or len(identity) != 5:
                    raise ValueError("invalid stored source")
                chunk = canonical.get(identity[0])
                if chunk is None and (resolver := getattr(index, "restore_chunk", None)) is not None:
                    chunk = resolver(identity)
                if chunk is None or identity != [chunk.id, chunk.document, chunk.revision,
                                                 chunk.start, chunk.end]:
                    raise ValueError("stored source identity mismatch")
                hits.append(Hit(chunk, 0.0, "stored_source"))
            state = (ConversationState.from_wire(entry["state"]) if "state" in entry
                     else ConversationState())
            if any(key not in {hit.chunk.id for hit in hits} for key in state.evidence_ids):
                raise ValueError("conversation state references an unverified source")
            restored.append(Exchange(entry["question"], entry["reply"], tuple(hits), state))
        return revision, tuple(restored)

    def save(self, key: SessionKey, revision: str, exchanges: tuple[Exchange, ...]) -> bool:
        entries = [{"question": t.question, "reply": t.reply,
                    "state": t.state.to_wire(),
                    "sources": [[h.chunk.id, h.chunk.document, h.chunk.revision,
                                 h.chunk.start, h.chunk.end] for h in t.citations]}
                   for t in exchanges[-3:]]
        payload = json.dumps(entries, ensure_ascii=False)
        if len(payload) > 32768:
            raise ValueError("conversation exceeds limit")
        scope, token = _key(key), uuid4().hex
        with self._connection(write=True) as db:
            changed = db.execute("""
                UPDATE conversations SET revision=?, exchanges=?, touched=?
                WHERE scope=? AND revision=?
            """, (token, payload, time_ns(), scope, revision)).rowcount
            self._prune(db)
        return changed == 1

    def reset(self, key: SessionKey) -> None:
        with self._connection(write=True) as db:
            db.execute("""
                INSERT INTO conversations VALUES (?, ?, '[]', ?)
                ON CONFLICT(scope) DO UPDATE SET revision=excluded.revision,
                    exchanges=excluded.exchanges, touched=excluded.touched
            """, (_key(key), uuid4().hex, time_ns()))
            self._prune(db)
