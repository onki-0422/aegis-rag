import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aegisrag.api import create_app
from aegisrag.contracts import AnswerResult
from aegisrag.conversation import ConversationService
from aegisrag.dialogue import DialogueProfile
from aegisrag.gateway import create_gateway
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus, read_documents
from aegisrag.support import SupportChain

pytestmark = pytest.mark.loopback_socketpair
ROOT = Path(__file__).resolve().parents[1] / "examples/dialogue/library"


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def backend():
    docs = read_documents(ROOT / "policies")
    profile = DialogueProfile.from_dict(json.loads((ROOT / "profile.json").read_text(encoding="utf-8")), docs)
    svc = ConversationService(SupportChain(
        indexes={"lexical": EvidenceIndex(Corpus.build(docs), docs)},
        generator=GroundedGenerator(MissingModel()),
    ), profile=profile)
    return TestClient(create_app(svc, diagnostics=True)), svc


def test_debug_metadata_and_task_control_preserve_v1_response():
    client, svc = backend()
    body = {"schema_version": 1, "session_id": "a", "question": "开放时间是什么？"}
    first = client.post("/debug/turn", json=body).json()
    assert first["response"]["reason"] == "needs_clarification"
    assert first["dialogue"]["phase"] == "awaiting_detail"
    assert [e["stage"] for e in first["events"]] == ["outcome"]
    second = client.post("/debug/turn", json=body | {"question": "东馆"}).json()
    assert second["dialogue"]["task_id"] == first["dialogue"]["task_id"]
    assert "8点到16点" in second["response"]["message"]
    ordinary = client.post("/v1/chat/turn", json=body | {"question": "借阅期限多久？"}).json()
    assert "dialogue" not in ordinary
    previous = svc.state("a")
    assert client.post("/v1/chat/task", json={"schema_version": 1, "session_id": "a", "action": "refund"}).status_code == 422
    assert svc.state("a") == previous
    assert client.post("/v1/chat/task", json={"schema_version": 1, "session_id": "a", "action": "resolved"}).json()["dialogue"]["phase"] == "resolved"


def test_gateway_task_operations_keep_other_callers_issues():
    client, _ = backend()
    def send(route, payload=None):
        response = client.request("GET" if payload is None else "POST", route, json=payload)
        assert response.status_code == 200
        return response.json()
    gateway = TestClient(create_gateway(send, {"a": "pw-a", "b": "pw-b"}))
    for user in ("a", "b"):
        gateway.post("/chat", auth=(user, "pw-" + user), json={"question": "开放时间是什么？"})
    a = gateway.post("/chat", auth=("a", "pw-a"), json={"question": "东馆"}).json()
    b = gateway.post("/chat", auth=("b", "pw-b"), json={"question": "西馆"}).json()
    assert a["dialogue"]["task_id"] != b["dialogue"]["task_id"]
    assert gateway.post("/task", auth=("a", "pw-a"), json={"action": "new_topic", "session_id": "b"}).status_code == 422
    gateway.post("/task", auth=("a", "pw-a"), json={"action": "new_topic"})
    preserved = gateway.post("/task", auth=("b", "pw-b"), json={"action": "continue"}).json()
    assert preserved["dialogue"]["details"] == {"branch": "西馆"}
    assert preserved["dialogue"]["task_id"] == b["dialogue"]["task_id"]
