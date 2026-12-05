"""Neutral acceptance independent of business labels and socket availability."""

import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aegisrag.api import ResetInput, TurnInput, create_app
from aegisrag.contracts import AnswerResult
from aegisrag.conversation import ConversationService
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.support import SupportChain

path = Path(__file__).resolve().parents[1] / "scripts/accept_generic_conversation.py"
spec = importlib.util.spec_from_file_location("accept_generic_conversation", path)
acceptance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acceptance)


class MissingQuoteModel:
    def answer(self, _query, _hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


@pytest.fixture
def setup():
    fixture = json.loads(acceptance.FIXTURE.read_text(encoding="utf-8"))
    corpus = Corpus.build(fixture["documents"])
    service = ConversationService(SupportChain(
        indexes={"lexical": EvidenceIndex(corpus, fixture["documents"])},
        generator=GroundedGenerator(MissingQuoteModel()), k=4,
    ))
    return fixture, corpus, create_app(service)


def test_neutral_conversation_contract_without_socket(setup):
    fixture, corpus, app = setup
    routes = {route.path: route.endpoint for route in app.routes}

    def post(route, payload):
        model = ResetInput if route.endswith("reset") else TurnInput
        return routes[route](model(**payload))

    records = acceptance.run_journeys(post, fixture, corpus.snapshot)
    failures = {r["id"]: r for r in records if not r["passed"]}
    assert not failures, json.dumps(failures, ensure_ascii=False, indent=2)
    assert any(
        source["start"] > 0
        for record in records for source in record["response"].get("sources", [])
    )


@pytest.mark.loopback_socketpair
def test_neutral_conversation_contract_over_asgi(setup):
    fixture, corpus, app = setup
    with TestClient(app) as client:
        def post(route, payload):
            response = client.post(route, json=payload)
            assert response.status_code == 200
            return response.json()

        records = acceptance.run_journeys(post, fixture, corpus.snapshot)
    assert all(r["passed"] for r in records), [r for r in records if not r["passed"]]


def test_acceptance_checker_rejects_empty_or_wrong_citations():
    step = {"session": "a", "expect": {
        "status": "answered", "contains": "9个月", "document": "lamp.md",
    }}
    response = {
        "schema_version": 1, "session_id": "a", "snapshot": "snapshot",
        "status": "answered", "message": "9个月", "sources": [],
    }
    documents = acceptance.normalized({"lamp.md": "保修9个月。"})
    assert not all(acceptance.check_response(step, response, documents, "snapshot").values())
    response["sources"] = [{
        "document": "lamp.md", "claim": "9个月", "passage": "保修9个月。",
        "start": 0, "end": 3,
    }]
    assert not acceptance.check_response(step, response, documents, "snapshot")["exact_sources"]


@pytest.mark.loopback_socketpair
@pytest.mark.parametrize("route,payload", [
    ("turn", {"schema_version": True, "session_id": "a", "question": "阅读灯保修期？"}),
    ("reset", {"schema_version": True, "session_id": "a"}),
    ("turn", {"schema_version": 1, "session_id": " ", "question": "保修期？"}),
    ("reset", {"schema_version": 1, "session_id": " "}),
    ("turn", {"schema_version": 1, "session_id": "a", "question": " "}),
    ("turn", {"schema_version": 1, "session_id": "a", "question": "保修期？", "extra": 1}),
    ("reset", {"schema_version": 1, "session_id": "a", "extra": 1}),
    ("turn", {"schema_version": 1, "session_id": "a", "question": "保修期？",
              "budget": {"steps": True, "retrievals": 1, "generations": 1}}),
])
def test_invalid_wire_requests_do_not_change_session(setup, route, payload):
    _, _, app = setup
    service_route = next(r for r in app.routes if r.path == "/v1/chat/turn")
    # A valid turn establishes context; rejected reset/turn inputs must not erase or replace it.
    service_route.endpoint(TurnInput(schema_version=1, session_id="a", question="阅读灯保修期多久？"))
    with TestClient(app) as client:
        assert client.post(f"/v1/chat/{route}", json=payload).status_code == 422
        followup = client.post("/v1/chat/turn", json={
            "schema_version": 1, "session_id": "a", "question": "它的保修期呢？",
        }).json()
    assert followup["status"] == "answered" and "9个月" in followup["message"]
