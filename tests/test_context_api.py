"""Public metadata is committed runtime context, scoped like the actual answer."""

import json

import pytest
from fastapi.testclient import TestClient

from aegisrag import api
from aegisrag.assistant import AssistantRuntime
from aegisrag.intent import DecisionEngine, KnowledgeFirstIntentProvider
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.retrieval.lexical import Corpus
from aegisrag.studio_api import create_catalog_app
from aegisrag.synthesis import CitedSynthesis
from aegisrag.trace_store import TraceStore
from aegisrag.workflow import MockOrderStore, SupportWorkflow


class ContextModel:
    failure = False
    clarify = False

    def complete_turn_plan(self, prompt):
        if self.failure:
            raise TimeoutError("synthetic private provider detail")
        return json.dumps({"action": "clarify" if self.clarify else "answer", "queries": [] if self.clarify else ["Cedar"],
                           "clarification": "Which room?" if self.clarify else "",
                           "parts": [{"quote": "Cedar evening duration", "lookup": "Cedar licensing period"},
                                     {"quote": "and parking fee?", "lookup": "parking tariff"}],
                           "state": {"topic": "continue", "goal": "Plan a visit",
                                     "objects": ["Cedar"], "constraints": [
                                         {"name": "time", "value": "evening", "quote": "evening"}]}})

    def complete_evidence_coverage(self, prompt):
        assert "Cedar licensing period" not in prompt.user
        return '{"facts":[{"id":1,"status":"supported","sources":[1]},' \
               '{"id":2,"status":"missing","sources":[]}]}'

    def complete_cited_reply(self, prompt):
        return '{"answer":"Cedar visits last two hours. Parking fee is unconfirmed.","sources":[1]}'

    def complete_support_verdict(self, prompt):
        return "SUPPORTED"


@pytest.fixture(params=["snapshot", "studio"])
def endpoint(request, tmp_path, monkeypatch):
    model = ContextModel()
    docs = {"guide.txt": "Cedar visits last two hours.",
            **{f"note{i}.txt": f"Notice {i} is green." for i in range(4)}}
    if request.param == "snapshot":
        monkeypatch.setattr(api, "LocalChat", lambda *a: model)
        corpus = Corpus.build(docs)
        snapshot = tmp_path / "index.json"
        snapshot.write_text(json.dumps({"format": "aegisrag-corpus-v1", "documents": docs,
                            "size": 512, "overlap": 64, "snapshot": corpus.snapshot}), encoding="utf-8")
        app = api.create_app(api.load_service(snapshot, tmp_path, tmp_path, "fixture", synthesis=True),
                             access_token="neutral-context-token", diagnostics=True)
        root = "/v1/chat"
    else:
        catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
        workspace = catalog.create_workspace("reader")
        kb = catalog.create_knowledge_base("reader", workspace, "Neutral context")
        catalog.publish(AccessScope("reader", workspace, kb), docs)
        runtime = AssistantRuntime(CitedSynthesis(model))
        workflow = SupportWorkflow(catalog, DecisionEngine(primary=KnowledgeFirstIntentProvider()),
                                   runtime.synthesis, MockOrderStore([]), assistant=runtime)
        app = create_catalog_app(catalog, {"neutral-context-token": "reader"}, workflow=workflow,
                                 trace_store=TraceStore(tmp_path / "traces.sqlite"))
        root = f"/v1/workspaces/{workspace}/knowledge-bases/{kb}/workflow"
    with TestClient(app) as client:
        client.headers["Authorization"] = "Bearer neutral-context-token"
        yield client, root, model


def body():
    return {"schema_version": 1, "session_id": "same", "question": "Cedar evening duration and parking fee?"}


@pytest.mark.loopback_socketpair
def test_state_and_partial_coverage_survive_actual_api_and_reset(endpoint):
    client, root, model = endpoint
    result = client.post(root + "/turn", json=body()).json()
    assert result["status"] == "answered", result
    state = result["conversation_state"]
    assert state["schema_version"] == 1 and state["goal"] == "Plan a visit"
    assert state["user_constraints"] == [{"name": "time", "value": "evening", "quote": "evening"}]
    assert state["evidence_ids"]
    coverage = result["evidence_coverage"]
    assert coverage["schema_version"] == 1
    assert coverage["user_question"] == body()["question"]
    for fact in coverage["facts"]:
        span = fact["request_span"]
        assert coverage["user_question"][span["start"]:span["end"]] == fact["question"]
    assert "".join(f["question"] for f in coverage["facts"]) == body()["question"]
    assert [f["status"] for f in coverage["facts"]] == ["supported", "missing"]
    assert coverage["facts"][0]["source_ids"] == state["evidence_ids"]
    assert coverage["facts"][1]["source_ids"] == []
    if root == "/v1/chat":
        debug = client.post("/debug/turn", json=body()).json()["response"]
        assert debug["evidence_coverage"] == coverage
    else:
        stream = client.post(root + "/stream", json=body())
        frames = stream.text.replace("\r\n", "\n").split("\n\n")
        terminal = [json.loads(f.split("data: ", 1)[1]) for f in frames if f.startswith("event: result")]
        assert len(terminal) == 1 and terminal[0]["evidence_coverage"] == coverage
        assert terminal[0]["conversation_state"] == state
    assert client.post(root + "/reset", json={"schema_version": 1, "session_id": "same"}).status_code == 200
    model.clarify = True
    clarified = client.post(root + "/turn", json={**body(), "question": "evening?"}).json()
    assert clarified["reason"] == "needs_clarification", clarified
    assert clarified["conversation_state"]["pending_choice"] == "Which room?"
    assert clarified["conversation_state"]["topic_id"] != state["topic_id"]
    assert "evidence_coverage" not in clarified


@pytest.mark.loopback_socketpair
def test_failure_and_unauthorized_responses_do_not_publish_old_context(endpoint):
    client, root, model = endpoint
    assert client.post(root + "/turn", json=body()).json()["status"] == "answered"
    model.failure = True
    failed = client.post(root + "/turn", json=body()).json()
    assert failed["status"] == "error"
    assert "conversation_state" not in failed and "evidence_coverage" not in failed
    assert "private" not in json.dumps(failed)
    model.failure = False
    recovered = client.post(root + "/turn", json=body()).json()
    assert recovered["status"] == "answered" and recovered["sources"]
    assert recovered["conversation_state"]["objects"] == ["Cedar"]
    client.headers["Authorization"] = "Bearer invalid"
    denied = client.post(root + "/turn", json=body())
    assert denied.status_code == 401
    assert "conversation_state" not in denied.text and "evidence_coverage" not in denied.text
