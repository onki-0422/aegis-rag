"""Request-local, bounded observations of work that actually executed."""

import re
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

_STAGES = {"workflow", "authorize", "decision", "decision.provider", "retrieval",
           "qa", "generation", "order_tool", "ticket_offer", "ticket_confirm", "planning", "state_update",
           "coverage", "catalog_filter"}
_STATUSES = {"answered", "abstained", "error"}
_INTENTS = {"knowledge_qa", "order_status", "small_talk", "human_escalation", "unknown"}
_REASONS = {"timeout", "provider_error", "invalid_result", "fallback_failed"}
_CHUNK_ID = re.compile(r"[0-9a-f]{64}\Z")
_ACTIVE: ContextVar["TraceBuffer | None"] = ContextVar("aegisrag_trace", default=None)
_STACK: ContextVar[tuple[str, ...]] = ContextVar("aegisrag_span_stack", default=())


def _safe_metadata(metadata: dict) -> dict:
    """A finite schema is safer than best-effort redaction of arbitrary values."""
    safe = {}
    for key, value in metadata.items():
        if key in {"chunk_ids", "cited_chunk_ids"}:
            if isinstance(value, (tuple, list)):
                safe[key] = [item for item in value[:16]
                             if isinstance(item, str) and _CHUNK_ID.fullmatch(item)]
        elif isinstance(value, str) and value in {
            "intent": _INTENTS, "result_status": _STATUSES,
            "action": {"answer", "compare", "steps", "explain", "clarify"},
            "tool": {"prior_sources", "read_collection", "search", "search_candidates"},
            "fallback_reason": _REASONS,
        }.get(key, ()):
            safe[key] = value
    return safe


class TraceBuffer:
    """At most 64 events, with a reserved terminal event for every start."""

    def __init__(self, on_event: Callable[[dict], None] | None = None) -> None:
        self.trace_id = uuid4().hex
        self.events: list[dict] = []
        self.truncated = False
        self._open: set[str] = set()
        self._on_event = on_event

    def _emit(self, stage: str, status: str, span_id: str,
              parent_span_id: str | None, elapsed_ms: float | None,
              metadata: dict) -> None:
        event = {
            "schema_version": 1, "trace_id": self.trace_id,
            "sequence": len(self.events) + 1, "span_id": span_id,
            "parent_span_id": parent_span_id, "stage": stage,
            "status": status, "at": datetime.now(UTC).isoformat(),
            "elapsed_ms": elapsed_ms, "metadata": _safe_metadata(metadata),
        }
        self.events.append(event)
        if self._on_event is not None:
            self._on_event(event)

    def start(self, stage: str, parent_span_id: str | None) -> str | None:
        if len(self.events) + len(self._open) + 2 > 64:
            self.truncated = True
            return None
        span_id = uuid4().hex
        self._open.add(span_id)
        self._emit(stage, "started", span_id, parent_span_id, None, {})
        return span_id

    def end(self, stage: str, status: str, span_id: str, parent_span_id: str | None,
            elapsed_ms: float, metadata: dict) -> None:
        self._open.remove(span_id)
        self._emit(stage, status, span_id, parent_span_id,
                   round(max(0.0, elapsed_ms), 3), metadata)

    def to_wire(self) -> dict:
        return {"schema_version": 1, "trace_id": self.trace_id,
                "truncated": self.truncated, "events": [
                    {**event, "metadata": dict(event["metadata"])} for event in self.events]}


class _Span:
    def __init__(self) -> None:
        self.metadata: dict = {}

    def annotate(self, **metadata: object) -> None:
        self.metadata.update(metadata)


def current_trace() -> TraceBuffer | None:
    return _ACTIVE.get()


@contextmanager
def capture_trace(trace: TraceBuffer | None = None):
    """Explicit request scope; no process-wide trace history or persistence."""
    trace = trace or TraceBuffer()
    token = _ACTIVE.set(trace)
    stack_token = _STACK.set(())
    try:
        yield trace
    finally:
        _STACK.reset(stack_token)
        _ACTIVE.reset(token)


@contextmanager
def span(stage: str):
    if stage not in _STAGES:
        raise ValueError("unsupported trace stage")
    observation = _Span()
    trace = current_trace()
    if trace is None:
        yield observation
        return
    parent = _STACK.get()[-1] if _STACK.get() else None
    span_id = trace.start(stage, parent)
    if span_id is None:
        yield observation
        return
    token = _STACK.set((*_STACK.get(), span_id))
    started = perf_counter()
    try:
        yield observation
    except BaseException:
        trace.end(stage, "failed", span_id, parent,
                  (perf_counter() - started) * 1000, {})
        raise
    else:
        trace.end(stage, "finished", span_id, parent,
                  (perf_counter() - started) * 1000, observation.metadata)
    finally:
        _STACK.reset(token)
