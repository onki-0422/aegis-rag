"""Apply a versioned operator-provided decision table to authorized order observations."""

import re
from dataclasses import dataclass

from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.service_orders import ORDER_STATUSES, Order
from aegisrag.support import Source


@dataclass(frozen=True)
class OrderFinding:
    order_id: str
    status: str
    outcome: str
    version_id: str
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class OrderPolicy:
    version_id: str
    clauses: dict[tuple[str, str], list[tuple[str, Source]]]

    @classmethod
    def load(cls, catalog: KnowledgeCatalog, scope: AccessScope, document: str, snapshot: str):
        version, source = catalog.read_bound_document(scope, document, snapshot)
        clauses = {}
        start = 0
        for line in source.splitlines(keepends=True):
            record = line.rstrip("\n")
            end = start + len(record)
            if record and not record.startswith("#"):
                fields = record.split("\t")
                if (len(fields) != 4 or not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", fields[0])
                        or fields[1] not in ORDER_STATUSES or fields[2] not in {"allowed", "denied", "review"}
                        or not fields[3].strip()):
                    raise ValueError("invalid order policy record")
                operation, status, outcome, wording = fields
                citation = Source(document, record, wording, end - len(wording), end)
                clauses.setdefault((operation, status), []).append((outcome, citation))
            start += len(line)
        return cls(version.id, clauses)

    def evaluate(self, operation: str, order: Order) -> OrderFinding:
        rows = self.clauses.get((operation, order.status), ())
        outcomes = {value for value, _ in rows}
        outcome = "conflicting" if len(outcomes) > 1 else next(iter(outcomes), "missing")
        return OrderFinding(order.order_id, order.status, outcome, self.version_id,
                            tuple(source for _, source in rows))
