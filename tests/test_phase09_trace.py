import json

import pytest

from aegisrag.contracts import AnswerResult
from aegisrag.grounded import GroundedGenerator
from aegisrag.intent import DecisionEngine, DecisionInput
from aegisrag.knowledge import AccessScope, KnowledgeCatalog, KnowledgeUnavailable
from aegisrag.tracing import capture_trace, current_trace, span
from aegisrag.workflow import MockOrderStore, SupportWorkflow


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def _fixture(tmp_path, *, engine=None, orders=None):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guides")
    scope = AccessScope("reader", workspace, kb)
    catalog.ingest_upload(scope, "guide.md",
                          b"Lantern uses a blue cable.\nDebug: https://example.test/?auth_token=private-123",
                          "upload")
    request = DecisionInput("reader", workspace, kb, "session-a",
                            "What cable does the lantern use?", catalog.current(scope).snapshot)
    workflow = SupportWorkflow(catalog, engine or DecisionEngine(),
                               GroundedGenerator(MissingModel()), orders or MockOrderStore([]))
    return catalog, scope, request, workflow


def _paired(events):
    started = {event["span_id"]: event for event in events if event["status"] == "started"}
    terminal = {event["span_id"]: event for event in events
                if event["status"] in {"finished", "failed"}}
    assert started.keys() == terminal.keys()
    for identity in started:
        assert started[identity]["stage"] == terminal[identity]["stage"]
        assert terminal[identity]["elapsed_ms"] >= 0


def test_actual_qa_trace_has_ordered_paired_spans_and_cited_ids(tmp_path):
    _, _, request, workflow = _fixture(tmp_path)
    with capture_trace() as trace:
        result = workflow.run(request)
    assert current_trace() is None
    assert result.status == "answered" and result.sources
    wire = trace.to_wire()
    events = wire["events"]
    assert wire["schema_version"] == 1 and len(events) >= 10
    assert [event["sequence"] for event in events] == list(range(1, len(events) + 1))
    assert {event["trace_id"] for event in events} == {wire["trace_id"]}
    assert all(event["schema_version"] == 1 for event in events)
    assert {event["stage"] for event in events} >= {
        "workflow", "authorize", "decision", "decision.provider", "retrieval", "qa", "generation"}
    _paired(events)
    retrieved = next(event for event in events
                     if event["stage"] == "retrieval" and event["status"] == "finished")
    answered = next(event for event in events
                    if event["stage"] == "qa" and event["status"] == "finished")
    assert answered["metadata"]["cited_chunk_ids"]
    assert set(answered["metadata"]["cited_chunk_ids"]) <= set(
        retrieved["metadata"]["chunk_ids"])
    assert "private-123" not in json.dumps(wire)
    assert request.question not in json.dumps(wire)


def test_provider_and_tool_failures_are_paired_without_exception_text(tmp_path):
    class FailingProvider:
        provider_id = "fixture-v1"

        def classify(self, request, *, deadline):
            raise RuntimeError("private-provider-secret")

    class FailingOrders:
        def lookup(self, request, order_id):
            raise OSError("private-order-secret")

    _, _, request, workflow = _fixture(tmp_path, engine=DecisionEngine(primary=FailingProvider()),
                                       orders=FailingOrders())
    with capture_trace() as trace:
        answered = workflow.run(request)
    assert answered.status == "answered"
    events = trace.to_wire()["events"]
    _paired(events)
    assert any(event["stage"] == "decision.provider" and event["status"] == "failed"
               for event in events)
    assert any(event["stage"] == "decision.provider" and event["status"] == "finished"
               for event in events)
    assert "private-provider-secret" not in json.dumps(trace.to_wire())

    order_request = DecisionInput(request.principal, request.workspace_id, request.kb_id,
                                  request.session_id, "Where is my order status?", request.snapshot)
    with capture_trace() as order_trace:
        failed = workflow.run(order_request, order_id="ORD-1001")
    assert failed.status == "error" and failed.reason == "order_tool_failed"
    _paired(order_trace.to_wire()["events"])
    assert any(event["stage"] == "order_tool" and event["status"] == "failed"
               for event in order_trace.to_wire()["events"])
    assert "private-order-secret" not in json.dumps(order_trace.to_wire())


def test_foreign_scope_fails_before_provider_or_retrieval(tmp_path):
    _, scope, request, workflow = _fixture(tmp_path)
    foreign = DecisionInput("foreign", scope.workspace_id, scope.kb_id, request.session_id,
                            request.question, request.snapshot)
    with capture_trace() as trace, pytest.raises(KnowledgeUnavailable):
        workflow.run(foreign)
    events = trace.to_wire()["events"]
    _paired(events)
    assert {event["stage"] for event in events} == {"workflow", "authorize"}
    assert all(event["status"] in {"started", "failed"} for event in events)


def test_trace_event_cap_keeps_complete_pairs():
    with capture_trace() as trace:
        for _ in range(40):
            with span("qa"):
                pass
    wire = trace.to_wire()
    assert len(wire["events"]) <= 64 and wire["truncated"] is True
    _paired(wire["events"])


def test_trace_metadata_schema_discards_untrusted_values_and_tracks_parent():
    with capture_trace() as trace, span("workflow"), span("qa") as observation:
        observation.annotate(question="private-question", error="private-error",
                             intent=["private-list"], result_status="answered",
                             chunk_ids=["not-a-chunk", "a" * 64])
    events = trace.to_wire()["events"]
    inner = next(event for event in events if event["stage"] == "qa"
                 and event["status"] == "finished")
    outer = next(event for event in events if event["stage"] == "workflow"
                 and event["status"] == "started")
    assert inner["parent_span_id"] == outer["span_id"]
    assert inner["metadata"] == {"result_status": "answered", "chunk_ids": ["a" * 64]}
    assert "private" not in json.dumps(trace.to_wire())
