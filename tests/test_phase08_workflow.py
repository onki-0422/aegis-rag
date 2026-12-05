import pytest
from fastapi.testclient import TestClient

from aegisrag.contracts import AnswerResult, Citation
from aegisrag.grounded import GroundedGenerator
from aegisrag.intent import DecisionEngine, DecisionInput, IntentDecision
from aegisrag.knowledge import AccessScope, KnowledgeCatalog, KnowledgeUnavailable
from aegisrag.studio_api import create_catalog_app
from aegisrag.workflow import MockOrder, MockOrderStore, SupportWorkflow


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def _fixture(tmp_path, *, generator=None, orders=None, engine=None):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guides")
    scope = AccessScope("reader", workspace, kb)
    catalog.ingest_upload(scope, "guide.md", b"Lantern uses a blue cable.", "upload")
    snapshot = catalog.current(scope).snapshot
    request = lambda question, session="session-a": DecisionInput(
        "reader", workspace, kb, session, question, snapshot)
    workflow = SupportWorkflow(catalog, engine or DecisionEngine(),
                               generator or GroundedGenerator(MissingModel()),
                               orders or MockOrderStore([MockOrder("reader", workspace,
                                                                  "session-a", "ORD-1001", "in_transit")]))
    return catalog, scope, request, workflow


def test_five_bounded_branches_and_grounded_qa(tmp_path):
    _, _, request, workflow = _fixture(tmp_path)
    qa = workflow.run(request("What cable does the lantern use?"))
    assert qa.status == "answered" and qa.decision.decision.intent == "knowledge_qa"
    assert qa.sources and qa.sources[0].claim in qa.message
    assert "blue cable" in qa.message
    assert qa.steps == ("authorize", "decide", "knowledge_qa", "done")
    assert qa.version_id is not None
    order = workflow.run(request("Where is my order status?"), order_id="ORD-1001")
    assert order.status == "answered" and order.order_status == "in_transit"
    assert order.sources == () and order.steps == ("authorize", "decide", "order_status", "done")
    small = workflow.run(request("Hello"))
    assert small.status == "answered" and small.sources == ()
    assert small.steps == ("authorize", "decide", "small_talk", "done")
    human = workflow.run(request("Please connect me to a human agent."))
    assert human.status == "abstained" and human.reason == "human_handoff_requested"
    assert human.steps == ("authorize", "decide", "human_escalation", "done")
    unknown = workflow.run(request("Please arrange something."))
    assert unknown.status == "abstained" and unknown.reason == "needs_clarification"
    assert unknown.steps == ("authorize", "decide", "unknown", "done")


def test_missing_evidence_stale_snapshot_and_bad_citation_fail_closed(tmp_path):
    catalog, scope, request, workflow = _fixture(tmp_path)
    absent = workflow.run(request("What color is the beacon?"))
    assert absent.status == "abstained" and absent.sources == ()
    assert absent.reason in {"no_evidence", "no_supported_sentence"}

    class BadGenerator:
        def answer(self, query, hits):
            chunk = hits[0].chunk
            return AnswerResult(1, "answered", "fabricated", (
                Citation("fabricated", chunk.id, chunk.end + 1, chunk.end + 11),),
                "bad_fixture")

    bad = SupportWorkflow(catalog, DecisionEngine(), BadGenerator(), MockOrderStore([]))
    invalid = bad.run(request("What cable does the lantern use?"))
    assert invalid.status == "error" and invalid.reason == "invalid_provider_data"
    assert invalid.sources == ()
    catalog.ingest_upload(scope, "second.md", b"Beacon uses a green cable.", "second")
    stale = workflow.run(request("What cable does the lantern use?"))
    assert stale.status == "abstained" and stale.reason == "stale_snapshot"
    assert stale.sources == ()


def test_order_scope_missing_id_and_tool_failure_do_not_leak(tmp_path):
    catalog, scope, request, workflow = _fixture(tmp_path)
    missing = workflow.run(request("Where is my order status?"))
    assert missing.status == "abstained" and missing.reason == "needs_order_id"
    assert workflow.run(request("Where is my order status?", "session-other"),
                        order_id="ORD-1001").reason == "order_unavailable"
    other_workspace = catalog.create_workspace("other")
    other_kb = catalog.create_knowledge_base("other", other_workspace, "Guides")
    other_scope = AccessScope("other", other_workspace, other_kb)
    catalog.ingest_upload(other_scope, "guide.md", b"Lantern uses a green cable.", "other")
    foreign_request = DecisionInput("other", other_workspace, other_kb, "session-a",
                                    "Where is my order status?", catalog.current(other_scope).snapshot)
    assert workflow.run(foreign_request, order_id="ORD-1001").reason == "order_unavailable"

    class BrokenStore:
        def lookup(self, request, order_id):
            raise OSError("private-tool-secret")

    broken = SupportWorkflow(catalog, DecisionEngine(), GroundedGenerator(MissingModel()),
                             BrokenStore())
    failed = broken.run(request("Where is my order status?"), order_id="ORD-1001")
    assert failed.status == "error" and failed.reason == "order_tool_failed"
    assert "private-tool-secret" not in failed.message
    with pytest.raises(KnowledgeUnavailable):
        workflow.run(DecisionInput("other", scope.workspace_id, scope.kb_id, "session-a",
                                   "Where is my order status?", catalog.current(scope).snapshot),
                     order_id="ORD-1001")


def test_provider_switch_keeps_authorized_request_object(tmp_path):
    class Provider:
        provider_id = "fixture-v1"

        def classify(self, request, *, deadline):
            seen.append(request)
            return IntentDecision(1, "knowledge_qa")

    seen = []
    _, _, request, workflow = _fixture(tmp_path, engine=DecisionEngine(primary=Provider()))
    original = request("What cable does the lantern use?")
    result = workflow.run(original)
    assert seen == [original] and result.decision.request is original
    assert result.status == "answered"


def test_scope_rejection_precedes_decision_and_order_tool(tmp_path):
    catalog, scope, _, _ = _fixture(tmp_path)

    class ForbiddenEngine:
        def decide(self, request):
            pytest.fail("foreign request reached decision provider")

    class ForbiddenOrders:
        def lookup(self, request, order_id):
            pytest.fail("foreign request reached order tool")

    workflow = SupportWorkflow(catalog, ForbiddenEngine(), GroundedGenerator(MissingModel()),
                               ForbiddenOrders())
    with pytest.raises(KnowledgeUnavailable):
        workflow.run(DecisionInput("foreign", scope.workspace_id, scope.kb_id,
                                   "session-a", "Where is my order status?",
                                   catalog.current(scope).snapshot), order_id="ORD-1001")


@pytest.mark.loopback_socketpair
def test_scoped_workflow_http_uses_server_identity_and_sanitized_errors(tmp_path):
    catalog, scope, _, workflow = _fixture(tmp_path)
    catalog.create_workspace("other")
    app = create_catalog_app(catalog, {"reader-token": "reader", "other-token": "other"},
                             workflow=workflow)
    client = TestClient(app)
    root = f"/v1/workspaces/{scope.workspace_id}/knowledge-bases/{scope.kb_id}"
    own = {"Authorization": "Bearer reader-token"}
    foreign = {"Authorization": "Bearer other-token"}
    qa = client.post(f"{root}/workflow/turn", headers=own,
                     json={"schema_version": 1, "session_id": "session-a",
                           "question": "What cable does the lantern use?"})
    assert qa.status_code == 200 and qa.json()["status"] == "answered"
    assert qa.json()["sources"] and "blue cable" in qa.json()["message"]
    assert client.post(f"{root}/workflow/turn", headers=foreign,
                       json={"schema_version": 1, "session_id": "session-a",
                             "question": "What cable?"}).status_code == 404
    assert client.post(f"{root}/workflow/turn",
                       json={"schema_version": 1, "session_id": "session-a",
                             "question": "What cable?"}).status_code == 401
    order = client.post(f"{root}/workflow/turn", headers=own,
                        json={"schema_version": 1, "session_id": "session-a",
                              "question": "Where is my order status?",
                              "order_id": "ORD-1001"})
    assert order.status_code == 200 and order.json()["order_status"] == "in_transit"
    missing = client.post(f"{root}/workflow/turn", headers=own,
                          json={"schema_version": 1, "session_id": "session-other",
                                "question": "Where is my order status?",
                                "order_id": "ORD-1001"})
    assert missing.json()["reason"] == "order_unavailable"
    malformed = client.post(f"{root}/workflow/turn", headers=own,
                            content=b'{"schema_version":1,"session_id":"session-a","question":"private-value","extra":1}')
    assert malformed.status_code == 400 and "private-value" not in malformed.text
    with pytest.raises(ValueError, match="same catalog"):
        create_catalog_app(KnowledgeCatalog(tmp_path / "other.sqlite"),
                           {"reader-token": "reader"}, workflow=workflow)
