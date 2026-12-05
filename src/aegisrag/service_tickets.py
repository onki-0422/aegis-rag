"""Local handoff receipts bound to one authorized and versioned order selection."""

import json
import secrets
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from uuid import uuid4

from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.service_orders import Order, OrderStore


class TicketLedger:
    def __init__(self, store: OrderStore, catalog: KnowledgeCatalog):
        self.store, self.catalog = store, catalog
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS ticket_offers (
                code TEXT PRIMARY KEY, principal TEXT NOT NULL, workspace TEXT NOT NULL, kb TEXT NOT NULL,
                session TEXT NOT NULL, revision INTEGER NOT NULL, source_version TEXT NOT NULL,
                order_id TEXT NOT NULL, status TEXT NOT NULL, operation TEXT NOT NULL,
                UNIQUE(principal,workspace,kb,session,revision))""")
            db.execute("""CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY, offer_code TEXT NOT NULL UNIQUE REFERENCES ticket_offers(code),
                order_id TEXT NOT NULL, operation TEXT NOT NULL, created_at TEXT NOT NULL)""")

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.store.path, timeout=2)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("ATTACH DATABASE ? AS catalog", (str(self.catalog.path),))
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def _current(db, key, revision, version, order_id, status, operation):
        # Both DBs are locked until the offer or confirmed ticket commits.
        return db.execute("""SELECT 1 FROM order_sessions AS s
            JOIN orders AS o ON (o.principal,o.workspace,o.kb)=(s.principal,s.workspace,s.kb)
            JOIN catalog.knowledge_bases AS k ON k.id=s.kb AND k.workspace_id=s.workspace
            JOIN catalog.workspaces AS w ON w.id=k.workspace_id AND w.owner=s.principal
            WHERE (s.principal,s.workspace,s.kb,s.session)=(?,?,?,?) AND s.revision=?
            AND s.source_version=? AND k.active_version=s.source_version AND s.selection=?
            AND s.operation=? AND o.order_id=? AND o.status=?""",
                          (*key, revision, version, json.dumps([order_id]), operation, order_id, status)).fetchone()

    def offer(self, scope: AccessScope, session: str, version: str, revision: int,
              order: Order, operation: str) -> str | None:
        key = scope.principal, scope.workspace_id, scope.kb_id, session
        with self._transaction() as db:
            if not operation or not self._current(db, key, revision, version, order.order_id, order.status, operation):
                return None
            db.execute("""INSERT INTO ticket_offers VALUES (?,?,?,?,?,?,?,?,?,?)
                          ON CONFLICT(principal,workspace,kb,session,revision) DO NOTHING""",
                       (secrets.token_hex(8), *key, revision, version, order.order_id, order.status, operation))
            saved = db.execute("""SELECT code FROM ticket_offers WHERE
                (principal,workspace,kb,session,revision,source_version,order_id,status,operation)=(?,?,?,?,?,?,?,?,?)""",
                               (*key, revision, version, order.order_id, order.status, operation)).fetchone()
            return saved[0] if saved else None

    def confirm(self, scope: AccessScope, session: str, code: str) -> str | None:
        key = scope.principal, scope.workspace_id, scope.kb_id, session
        with self._transaction() as db:
            row = db.execute("""SELECT o.revision,o.source_version,o.order_id,o.status,o.operation,t.ticket_id
                FROM ticket_offers AS o LEFT JOIN tickets AS t ON t.offer_code=o.code
                WHERE (o.principal,o.workspace,o.kb,o.session,o.code)=(?,?,?,?,?)""", (*key, code)).fetchone()
            if not row:
                return None
            if row[5]:
                return row[5]
            if not self._current(db, key, *row[:5]):
                return None
            ticket_id = "T-" + uuid4().hex
            db.execute("INSERT INTO tickets VALUES (?,?,?,?,?)",
                       (ticket_id, code, row[2], row[4], datetime.now(UTC).isoformat()))
            return ticket_id
