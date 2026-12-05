"""Bounded support workflow over an authorized catalog and synthetic orders."""

import re
import sqlite3
from dataclasses import asdict, dataclass, replace
from datetime import date
from typing import Literal

from aegisrag.assistant import AssistantRuntime
from aegisrag.baseline import Generator, generation_requirement
from aegisrag.catalog_conversation import recommend
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.conversation_state import ConversationState
from aegisrag.coverage import CoverageReport
from aegisrag.intent import DecisionEngine, DecisionInput, DecisionOutcome, Intent
from aegisrag.knowledge import (
    AccessScope,
    CatalogEncoder,
    KnowledgeCatalog,
    KnowledgeUnavailable,
)
from aegisrag.order_conversation import OrderConversation
from aegisrag.procedure_guide import read_procedure
from aegisrag.retrieval.lexical import Hit
from aegisrag.service_orders import (
    ORDER_ID,
    ORDER_STATUSES,
    OrderRead,
    OrderStatus,
    OrderStore,
    SelectionChanged,
)
from aegisrag.service_policy import OrderFinding
from aegisrag.support import Source, SupportChain, response_context
from aegisrag.tracing import span


@dataclass(frozen=True)
class MockOrder:
    principal: str
    workspace_id: str
    session_id: str
    order_id: str
    status: OrderStatus

    def __post_init__(self) -> None:
        if (any(not isinstance(value, str) or not value.strip()
                for value in (self.principal, self.workspace_id, self.session_id))
                or not isinstance(self.order_id, str)
                or not ORDER_ID.fullmatch(self.order_id)
                or self.status not in ORDER_STATUSES):
            raise ValueError("invalid synthetic order")


class MockOrderStore:
    """An exact scope/session keyed fixture store; it never calls an external system."""

    def __init__(self, orders: list[MockOrder]):
        self._orders: dict[tuple[str, str, str, str], OrderStatus] = {}
        for order in orders:
            key = (order.principal, order.workspace_id, order.session_id, order.order_id)
            if key in self._orders:
                raise ValueError("duplicate synthetic order")
            self._orders[key] = order.status

    def lookup(self, request: DecisionInput, order_id: str) -> OrderStatus | None:
        return self._orders.get((request.principal, request.workspace_id,
                                 request.session_id, order_id))


class _PinnedIndex:
    """Give the existing QA chain only hits from one authorized catalog read."""

    def __init__(self, snapshot: str, query: str, hits: tuple[Hit, ...]):
        self.snapshot = snapshot
        self.query = query
        self.hits = hits

    def search(self, query: str, k: int) -> list[Hit]:
        if query != self.query:
            raise ValueError("pinned query mismatch")
        return list(self.hits[:k])


@dataclass(frozen=True)
class WorkflowResult:
    decision: DecisionOutcome
    status: Literal["answered", "abstained", "error"]
    reason: str
    message: str
    sources: tuple[Source, ...]
    version_id: str | None
    order_status: OrderStatus | None
    steps: tuple[str, ...]
    conversation_state: ConversationState | None = None
    evidence_coverage: CoverageReport | None = None
    order_evidence: OrderRead | None = None
    order_findings: tuple[OrderFinding, ...] = ()
    confirmation_code: str | None = None
    ticket_id: str | None = None

    def to_wire(self) -> dict:
        """Carry verified sources and a bounded trace, not raw decision input."""
        return {"schema_version": 1, "decision": self.decision.to_wire(),
                "status": self.status, "reason": self.reason, "message": self.message,
                "sources": [asdict(source) for source in self.sources],
                "version_id": self.version_id, "order_status": self.order_status,
                "steps": list(self.steps),
                **({"order_evidence": self.order_evidence.to_wire()} if self.order_evidence else {}),
                **({"order_findings": [asdict(f) for f in self.order_findings]} if self.order_findings else {}),
                **({"confirmation_code": self.confirmation_code} if self.confirmation_code else {}),
                **({"ticket_id": self.ticket_id} if self.ticket_id else {}),
                **response_context(self.conversation_state, self.evidence_coverage)}


class SupportWorkflow:
    """Authorize, decide, execute one of five branches, then terminate."""

    def __init__(self, catalog: KnowledgeCatalog, engine: DecisionEngine,
                 generator: Generator, orders: MockOrderStore | OrderStore, *, encoder: CatalogEncoder | None = None,
                 assistant: AssistantRuntime | None = None, order_chat: OrderConversation | None = None):
        self.catalog = catalog
        self.engine = engine
        self.generator = generator
        self.orders = orders
        self.encoder = encoder
        self.assistant = assistant
        self.order_chat = order_chat
        self.required_generations = generation_requirement(generator)

    @staticmethod
    def _result(decision: DecisionOutcome, status: Literal["answered", "abstained", "error"],
                reason: str, message: str, *, sources: tuple[Source, ...] = (),
                version_id: str | None = None,
                order_status: OrderStatus | None = None,
                conversation_state: ConversationState | None = None,
                evidence_coverage: CoverageReport | None = None) -> WorkflowResult:
        intent: Intent = decision.decision.intent
        return WorkflowResult(decision, status, reason, message, sources, version_id,
                              order_status, ("authorize", "decide", intent, "done"),
                              conversation_state, evidence_coverage)

    def run(self, request: DecisionInput, *, order_id: str | None = None) -> WorkflowResult:
        if not isinstance(request, DecisionInput):
            raise TypeError("expected a decision input")
        with span("workflow") as workflow_trace:
            scope = AccessScope(request.principal, request.workspace_id, request.kb_id)
            with span("authorize"):
                self.catalog.verify_scope(scope)
            with span("decision") as decision_trace:
                decision = self.engine.decide(request)
                decision_trace.annotate(intent=decision.decision.intent,
                                        fallback_reason=decision.fallback_reason)
            intent = decision.decision.intent
            service = None
            if self.order_chat and self.order_chat.scope == scope:
                if order_id is None:
                    service = self.order_chat.respond(request)
                elif intent != "order_status":
                    try:
                        self.order_chat.store.reset_selection(scope, request.session_id)
                    except sqlite3.Error:
                        return self._result(decision, "error", "order_tool_failed", "订单服务暂时不可用。")
            if service is not None:
                sources = tuple(dict.fromkeys(source for finding in service.findings for source in finding.sources))
                result = self._result(decision, service.status, service.reason, service.message, sources=sources,
                                      version_id=service.findings[0].version_id if service.findings else None)
                result = replace(result, order_evidence=service.read, order_findings=service.findings,
                                 confirmation_code=service.confirmation_code, ticket_id=service.ticket_id,
                                 steps=("authorize", "decide", "order_service", "done"))
            elif intent == "knowledge_qa":
                result = self._knowledge(scope, decision)
            elif intent == "order_status":
                result = self._order(decision, order_id)
            elif intent == "small_talk":
                result = self._result(decision, "answered", "small_talk",
                                      "Hello. Ask a question about this knowledge base.")
            elif intent == "human_escalation":
                result = self._result(decision, "abstained", "human_handoff_requested",
                                      "A human handoff was requested.")
            else:
                result = self._result(decision, "abstained", "needs_clarification",
                                      "Please clarify what you need.")
            workflow_trace.annotate(result_status=result.status)
            return result

    def _knowledge(self, scope: AccessScope, decision: DecisionOutcome) -> WorkflowResult:
        request = decision.request
        try:
            if self.assistant is not None:
                version, index, _ = self.catalog.open_index(scope, encoder=self.encoder)
                if version.snapshot != request.snapshot:
                    return self._result(decision, "abstained", "stale_snapshot",
                                        "The knowledge base changed. Please retry.", version_id=version.id)
                key = (scope.principal, scope.workspace_id, scope.kb_id, version.id, request.session_id)
                try:
                    recommendation = recommend(self.catalog, scope, version, index, self.assistant.store,
                                               key, request.question, self.assistant.synthesis.chat)
                    procedure = read_procedure(self.catalog, scope, version, request.question) if recommendation is None else None
                except (sqlite3.Error, TimeoutError, ValueError):
                    return self._result(decision, "error", "catalog_unavailable", "配置资料暂时不可用，请重试。")
                if recommendation:
                    status = {"catalog_options": "answered", "catalog_use_case": "answered",
                              "catalog_specification": "answered", "catalog_session_changed": "error"}.get(
                        recommendation.reason, "abstained")
                    return self._result(decision, status, recommendation.reason, recommendation.message,
                                        sources=recommendation.sources, version_id=version.id)
                if procedure:
                    return self._result(decision, "answered", "source_procedure", procedure.claim,
                                        sources=(procedure,), version_id=version.id)
                with span("qa") as trace:
                    turn = self.assistant.turn(key, request.question, index)
                    trace.annotate(result_status=turn.result.status,
                                   cited_chunk_ids=[c.chunk_id for c in turn.result.citations])
                return self._result(decision, turn.result.status, turn.result.reason, turn.message,
                                    sources=turn.sources, version_id=version.id,
                                    conversation_state=turn.conversation_state,
                                    evidence_coverage=turn.evidence_coverage)
            with span("retrieval") as retrieval_trace:
                search = self.catalog.search(scope, request.question, encoder=self.encoder)
                retrieval_trace.annotate(chunk_ids=[hit.chunk.id for hit in search.hits[:4]])
        except KnowledgeUnavailable:
            return self._result(decision, "abstained", "no_evidence",
                                "The knowledge base has no evidence for this question.")
        if search.version.snapshot != request.snapshot:
            return self._result(decision, "abstained", "stale_snapshot",
                                "The knowledge base changed. Please retry.",
                                version_id=search.version.id)
        pinned = _PinnedIndex(search.version.snapshot, request.question, search.hits)
        strategy = "hybrid" if self.encoder is not None else "lexical"
        chain = SupportChain(indexes={strategy: pinned}, generator=self.generator,
                             strategy=strategy, k=4)
        with span("qa") as qa_trace:
            turn = chain.invoke(QueryRequest(1, request.session_id + ":workflow", request.question,
                                             "conventional", search.version.snapshot,
                                             "workflow-v1", Budget(1 + self.required_generations,
                                                                   1, self.required_generations)))
            qa_trace.annotate(result_status=turn.result.status,
                              cited_chunk_ids=[citation.chunk_id
                                               for citation in turn.result.citations])
        return self._result(decision, turn.result.status, turn.result.reason, turn.message,
                            sources=turn.sources, version_id=search.version.id)

    def _order(self, decision: DecisionOutcome, order_id: str | None) -> WorkflowResult:
        if isinstance(self.orders, OrderStore):
            return self._read_service_orders(decision, order_id, self.orders)
        if order_id is None:
            return self._result(decision, "abstained", "needs_order_id",
                                "Please provide the order ID.")
        if not isinstance(order_id, str) or not ORDER_ID.fullmatch(order_id):
            return self._result(decision, "abstained", "order_unavailable",
                                "No order status is available for this session.")
        try:
            with span("order_tool"):
                status = self.orders.lookup(decision.request, order_id)
        except Exception:  # noqa: BLE001 - mock tool boundary must not expose details
            return self._result(decision, "error", "order_tool_failed",
                                "Order status is unavailable right now.")
        if status is None:
            return self._result(decision, "abstained", "order_unavailable",
                                "No order status is available for this session.")
        return self._result(decision, "answered", "mock_order_status",
                            f"Order {order_id}: {status}.", order_status=status)

    def _read_service_orders(self, decision: DecisionOutcome, order_id: str | None,
                             store: OrderStore) -> WorkflowResult:
        request = decision.request
        scope = AccessScope(request.principal, request.workspace_id, request.kb_id)
        try:
            bound_read = order_id is not None and self.order_chat is not None and self.order_chat.scope == scope
            if bound_read:
                version = self.catalog.current(scope)
                if request.snapshot != version.snapshot:
                    raise SelectionChanged("source version changed")
                prior = store.selection(scope, request.session_id, version.id)
                store.save_selection(scope, request.session_id, version.id, prior.revision, (), "")
            with span("order_tool"):
                if order_id is not None:
                    read = store.by_id(scope, order_id)
                    if not read.orders:
                        return self._result(decision, "abstained", "order_unavailable",
                                            "No matching order is available.")
                    order = read.orders[0]
                    if bound_read:
                        store.save_selection(scope, request.session_id, version.id, prior.revision + 1,
                                             (order.order_id,), "")
                    result = self._result(decision, "answered", "order_status_read",
                                          f"Order {order.order_id}: {order.status}.", order_status=order.status)
                else:
                    dates = set(re.findall(r"(?<!\d)[0-9]{4}-[0-9]{2}-[0-9]{2}(?!\d)", request.question))
                    if len(dates) != 1:
                        return self._result(decision, "abstained", "needs_order_selector",
                                            "Which order ID or calendar date should I look up?")
                    read = store.on_day(scope, date.fromisoformat(dates.pop()))
                    message = "\n".join(f"{o.order_id}: {o.status}" for o in read.orders) or "No orders on that date."
                    if read.has_more:
                        message += "\nAdditional orders exist. Please specify an order ID."
                    result = self._result(decision, "answered", "orders_by_day", message)
        except ValueError:
            return self._result(decision, "abstained", "invalid_order_selector", "Check the order ID or date.")
        except (KnowledgeUnavailable, SelectionChanged):
            return self._result(decision, "error", "order_session_changed", "Order context changed. Please retry.")
        except sqlite3.Error:
            return self._result(decision, "error", "order_tool_failed", "Order status is unavailable right now.")
        return replace(result, order_evidence=read)
