import pytest
from fastapi.testclient import TestClient

from aegisrag.api import create_app
from aegisrag.contracts import AnswerResult
from aegisrag.conversation import ConversationService
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.support import SupportChain

pytestmark = pytest.mark.loopback_socketpair


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def service():
    docs = {"lamp.md": "# 阅读灯\n阅读灯保修期是9个月。\n"}
    return ConversationService(SupportChain(
        indexes={"lexical": EvidenceIndex(Corpus.build(docs), docs)},
        generator=GroundedGenerator(MissingModel()),
    ))


def test_backend_readiness_auth_and_diagnostics():
    client = TestClient(create_app(service(), access_token="test-only", diagnostics=True))
    assert client.get("/health/ready").status_code == 401
    client.headers["Authorization"] = "Bearer test-only"
    assert client.get("/health/ready").json()["ready"] is True
    payload = {"schema_version": 1, "session_id": "a", "question": "它的保修期呢？"}
    clarification = client.post("/debug/turn", json=payload).json()
    assert [e["stage"] for e in clarification["events"]] == ["outcome"]
    payload["question"] = "阅读灯"
    answer = client.post("/debug/turn", json=payload).json()
    assert answer["response"]["status"] == "answered"
    assert [e["stage"] for e in answer["events"]] == ["retrieval", "generation", "outcome"]
    assert answer["events"][0]["candidates"][0]["document"] == "lamp.md"
    assert answer["events"][-1]["sources"] == answer["response"]["sources"]
    assert client.get("/debug/manifest").json()["method"] == "lexical"


def test_debug_routes_disabled_by_default():
    assert TestClient(create_app(service())).get("/debug/manifest").status_code == 404


def test_gateway_presentation_defaults_to_neutral_and_accepts_operator_hints():
    from pathlib import Path

    from aegisrag.gateway import create_gateway

    html = (Path(__file__).resolve().parents[1] / "src/aegisrag/web/index.html").read_text(encoding="utf-8")
    assert "L14" not in html and "L16" not in html

    def send(route, payload=None):
        assert route == "/debug/manifest" and payload is None
        return {"snapshot": "neutral", "documents": ["lamp.md"]}

    default = TestClient(create_gateway(send, {"reader": "local-test"}))
    neutral = default.get("/manifest", auth=("reader", "local-test")).json()["presentation"]
    assert neutral["examples"] == [] and "L14" not in str(neutral)

    configured = {"description": "仅为合成资料", "placeholder": "询问阅读灯", "examples": [
        {"label": "保修", "question": "阅读灯保修期多久？"},
    ]}
    client = TestClient(create_gateway(send, {"reader": "local-test"}, presentation=configured))
    assert client.get("/manifest", auth=("reader", "local-test")).json()["presentation"] == configured
    with pytest.raises(ValueError):
        create_gateway(send, {"reader": "local-test"}, presentation={"examples": [{"label": "x", "question": ""}]})


def test_gateway_rejects_stale_backend_before_running_a_turn():
    from aegisrag.gateway import create_gateway
    seen = []
    def send(route, payload=None):
        seen.append(route)
        return {"snapshot": "old-snapshot"}
    client = TestClient(create_gateway(send, {"a": "test"}, expected_snapshot="new-snapshot"))
    assert client.get("/manifest", auth=("a", "test")).status_code == 409
    assert client.post("/chat", json={"question": "保修多久？"}, auth=("a", "test")).status_code == 409
    assert client.post("/reset", json={}, auth=("a", "test")).status_code == 409
    assert set(seen) == {"/debug/manifest"}


def test_gateway_binds_sessions_and_never_accepts_a_client_session():
    from aegisrag.gateway import create_gateway
    backend = TestClient(create_app(service(), access_token="private", diagnostics=True))
    def send(route, payload=None):
        response = backend.request("GET" if payload is None else "POST", route,
                                   json=payload, headers={"Authorization": "Bearer private"})
        assert response.status_code == 200
        return response.json()
    client = TestClient(create_gateway(send, {"alice": "test-a", "bob": "test-b"}))
    assert client.get("/").status_code == 401
    alice = ("alice", "test-a")
    bob = ("bob", "test-b")
    assert client.get("/", auth=alice).status_code == 200
    assert client.post("/chat", auth=alice, json={"question": "阅读灯保修期多久？"}).json()["response"]["status"] == "answered"
    isolated = client.post("/chat", auth=bob, json={"question": "它的保修期呢？"}).json()
    assert isolated["response"]["reason"] == "missing_context"
    assert len(isolated["events"]) == 1
    assert client.post("/reset", auth=bob, json={}).status_code == 200
    assert client.post("/chat", auth=alice, json={"question": "它的保修期呢？"}).json()["response"]["status"] == "answered"
    for route, payload in (("/chat", {"question": "x", "session_id": "other"}),
                           ("/reset", {"session_id": "other"})):
        assert client.post(route, auth=bob, json=payload).status_code == 422


def test_execution_failure_and_redaction():
    from aegisrag.execution import safe
    assert "private-value" not in str(safe({"text": "api_key=private-value"}))
    assert "private-value" not in str(safe({"text": "https://example.org/?token=private-value"}))
    svc = service()
    class Failure:
        def answer(self, query, hits):
            raise TimeoutError("private failure")
    svc.chain.generator = Failure()
    client = TestClient(create_app(svc, diagnostics=True))
    result = client.post("/debug/turn", json={"schema_version": 1, "session_id": "a", "question": "阅读灯保修期？"}).json()
    assert result["response"]["reason"] == "provider_timeout"
    assert result["events"][1]["status"] == "error"
    assert result["events"][-1]["sources"] == []


def test_cli_rejects_public_binding_without_token(monkeypatch):
    from aegisrag.api import main
    monkeypatch.delenv("AEGISRAG_ACCESS_TOKEN", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["unused.json", "--gguf", "unused.gguf", "--llama-executable", "unused",
              "--device", "none", "--host", "0.0.0.0"])
    assert exc.value.code == 2


def test_startup_observations_are_separate_from_request_events(tmp_path):
    import json

    from aegisrag.api import load_service
    from aegisrag.execution import manifest
    docs = {"lamp.md": "# 阅读灯\r\n阅读灯保修期是9个月。\r\n"}
    corpus = Corpus.build(docs)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"format": "aegisrag-corpus-v1", "snapshot": corpus.snapshot,
                                    "documents": docs, "size": 512, "overlap": 64}))
    placeholder = tmp_path / "model"
    placeholder.touch()
    svc = load_service(snapshot, placeholder, placeholder, "none")
    observed = manifest(svc)["preparation"]
    assert [e["stage"] for e in observed] == ["normalization_chunking", "evidence_index"]
    assert all(e["kind"] == "startup_observation" and e["elapsed_ms"] >= 0 for e in observed)
    assert observed[0]["documents"] == 1
