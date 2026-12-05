"""Narrow order tools for the local synthetic support workflow."""

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from aegisrag.knowledge import AccessScope

OrderStatus = Literal["pending", "in_transit", "delivered"]
ORDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{2,31}\Z")
ORDER_STATUSES = {"pending", "in_transit", "delivered"}


@dataclass(frozen=True)
class Order:
    order_id: str
    status: OrderStatus
    placed_on: date

    def __post_init__(self):
        if (not isinstance(self.order_id, str) or not ORDER_ID.fullmatch(self.order_id)
                or self.status not in ORDER_STATUSES or type(self.placed_on) is not date):
            raise ValueError("invalid order fields")

    def to_wire(self):
        return {"order_id": self.order_id, "status": self.status, "placed_on": self.placed_on.isoformat()}


@dataclass(frozen=True)
class OrderRead:
    orders: tuple[Order, ...]
    read_at: datetime
    has_more: bool

    def to_wire(self):
        return {"orders": [o.to_wire() for o in self.orders],
                "read_at": self.read_at.isoformat(), "has_more": self.has_more}


@dataclass(frozen=True)
class OrderSelection:
    revision: int = 0
    order_ids: tuple[str, ...] = ()
    operation: str = ""


class SelectionChanged(RuntimeError):
    """Another turn or reset committed while this turn was planning."""


class OrderStore:
    max_list = 20

    def __init__(self, path: Path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version, = db.execute("PRAGMA user_version").fetchone()
            if version not in (0, 1, 2):
                raise ValueError("unsupported service order schema")
            db.execute("""CREATE TABLE IF NOT EXISTS orders (
                principal TEXT NOT NULL, workspace TEXT NOT NULL, kb TEXT NOT NULL,
                order_id TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','in_transit','delivered')),
                placed_on TEXT NOT NULL, PRIMARY KEY (principal,workspace,kb,order_id))""")
            db.execute("""CREATE INDEX IF NOT EXISTS orders_by_day
                          ON orders(principal,workspace,kb,placed_on,order_id)""")
            db.execute("""CREATE TABLE IF NOT EXISTS order_sessions (
                principal TEXT NOT NULL, workspace TEXT NOT NULL, kb TEXT NOT NULL, session TEXT NOT NULL,
                revision INTEGER NOT NULL, source_version TEXT NOT NULL, selection TEXT NOT NULL,
                operation TEXT NOT NULL, PRIMARY KEY (principal,workspace,kb,session))""")
            db.execute("PRAGMA user_version=2")

    def selection(self, scope: AccessScope, session: str, version: str) -> OrderSelection:
        with closing(sqlite3.connect(self.path, timeout=2)) as db:
            row = db.execute("""SELECT revision,source_version,selection,operation FROM order_sessions
                                WHERE principal=? AND workspace=? AND kb=? AND session=?""",
                             (scope.principal, scope.workspace_id, scope.kb_id, session)).fetchone()
        if not row:
            return OrderSelection()
        if row[1] != version:
            return OrderSelection(row[0])
        return OrderSelection(row[0], tuple(json.loads(row[2])), row[3])

    def save_selection(self, scope: AccessScope, session: str, version: str, revision: int,
                       orders: tuple[str, ...], operation: str):
        key = (scope.principal, scope.workspace_id, scope.kb_id, session)
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT revision FROM order_sessions WHERE principal=? AND workspace=?
                                AND kb=? AND session=?""", key).fetchone()
            if revision != (row[0] if row else 0):
                raise SelectionChanged("session changed")
            db.execute("""INSERT INTO order_sessions VALUES (?,?,?,?,?,?,?,?)
                          ON CONFLICT(principal,workspace,kb,session) DO UPDATE SET revision=excluded.revision,
                          source_version=excluded.source_version,selection=excluded.selection,
                          operation=excluded.operation""", (*key, revision + 1, version, json.dumps(orders), operation))

    def reset_selection(self, scope: AccessScope, session: str):
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("""INSERT INTO order_sessions VALUES (?,?,?,?,1,'','[]','')
                          ON CONFLICT(principal,workspace,kb,session) DO UPDATE SET revision=revision+1,
                          source_version='',selection='[]',operation=''""",
                       (scope.principal, scope.workspace_id, scope.kb_id, session))

    def seed(self, scope: AccessScope, orders: list[Order]) -> None:
        """Provision missing fixture records atomically. Reopening preserves operator data."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("""INSERT INTO orders(principal,workspace,kb,order_id,status,placed_on)
                              VALUES (?,?,?,?,?,?) ON CONFLICT(principal,workspace,kb,order_id) DO NOTHING""",
                           ((scope.principal, scope.workspace_id, scope.kb_id, o.order_id, o.status,
                             o.placed_on.isoformat()) for o in orders))

    def by_id(self, scope: AccessScope, order_id: str) -> OrderRead:
        if not isinstance(order_id, str) or not ORDER_ID.fullmatch(order_id):
            raise ValueError("invalid order ID")
        return self.for_ids(scope, (order_id,))

    def for_ids(self, scope: AccessScope, ids: tuple[str, ...]) -> OrderRead:
        if not 1 <= len(ids) <= self.max_list or any(not ORDER_ID.fullmatch(i) for i in ids):
            raise ValueError("invalid order selection")
        return self._select(scope, "order_id IN (" + ",".join("?" for _ in ids) + ")", ids)

    def on_day(self, scope: AccessScope, day: date) -> OrderRead:
        if type(day) is not date:
            raise ValueError("exact calendar day required")
        return self._select(scope, "placed_on = ?", (day.isoformat(),))

    def _select(self, scope: AccessScope, predicate: str, values: tuple[str, ...]) -> OrderRead:
        with closing(sqlite3.connect(self.path, timeout=2)) as db:
            rows = db.execute("""SELECT order_id,status,placed_on FROM orders
                              WHERE principal=? AND workspace=? AND kb=? AND """ + predicate
                              + " ORDER BY order_id LIMIT ?", (scope.principal, scope.workspace_id, scope.kb_id,
                                *values, self.max_list + 1)).fetchall()
            read_at = datetime.now(UTC)
        return OrderRead(tuple(Order(i, s, date.fromisoformat(d)) for i, s, d in rows[:self.max_list]),
                         read_at, len(rows) > self.max_list)
