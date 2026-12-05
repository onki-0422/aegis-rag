import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aegisrag.api import create_app, load_service
from aegisrag.conversation import ConversationService
from aegisrag.retrieval.lexical import Corpus, LexicalIndex, policy_tokens
from aegisrag.support import SupportChain

pytestmark = pytest.mark.loopback_socketpair


def test_api_new_turn_followup_quote_reset_and_typed_error():
    corpus = Corpus.build({"returns.md": "未拆封画笔签收后18天内可申请退货。"})
    seen = []

    def chat(messages):
        payload = json.loads(messages[1].content)
        seen.append(payload)
        if "超时" in payload["query"]:
            raise TimeoutError("offline timeout")
        doc = payload["evidence"][0]
        claim = "18天"
        start = doc["start"] + doc["text"].index(claim)
        return AIMessage(
            content=json.dumps(
                {
                    "schema_version": 1,
                    "status": "answered",
                    "answer": claim,
                    "reason": "policy_quote",
                    "citations": [
                        {
                            "claim": claim,
                            "chunk_id": doc["chunk_id"],
                            "start": start,
                            "end": start + len(claim),
                        }
                    ],
                }
            )
        )

    service = ConversationService(
        SupportChain(
            indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
            chat=RunnableLambda(chat),
        )
    )
    client = TestClient(create_app(service))
    base = {"schema_version": 1, "session_id": "customer-a"}
    first = client.post(
        "/v1/chat/turn", json=base | {"question": "未拆封画笔退货期限？"}
    )
    assert first.status_code == 200
    assert first.json()["snapshot"] == corpus.snapshot
    assert first.json()["status"] == "answered"
    (source,) = first.json()["sources"]
    assert source["document"] == "returns.md"
    assert source["passage"][source["start"] : source["end"]] == "18天"

    followup = client.post("/v1/chat/turn", json=base | {"question": "它的期限呢？"})
    assert followup.status_code == 200
    assert "画笔" in followup.json()["resolved_query"]
    assert followup.json()["message"] == "18天"
    assert len(seen) == 2

    failed = client.post("/v1/chat/turn", json=base | {"question": "画笔超时测试"})
    assert (failed.status_code, failed.json()["status"], failed.json()["reason"]) == (
        200,
        "error",
        "provider_timeout",
    )
    assert failed.json()["sources"] == []

    reset = client.post("/v1/chat/reset", json=base)
    assert reset.status_code == 200 and reset.json()["reset"] is True
    missing = client.post("/v1/chat/turn", json=base | {"question": "它的期限呢？"})
    assert missing.json()["reason"] == "missing_context"
    assert missing.json()["generations"] == 0
    assert len(seen) == 3


def test_api_rejects_invalid_wire_input():
    corpus = Corpus.build({"policy.md": "Policy"})
    service = ConversationService(
        SupportChain(
            indexes={"lexical": LexicalIndex(corpus)},
            chat=RunnableLambda(lambda _: None),
        )
    )
    client = TestClient(create_app(service))
    assert client.post(
        "/v1/chat/turn",
        json={"schema_version": 2, "session_id": "x", "question": "policy"},
    ).status_code == 422
    assert client.post(
        "/v1/chat/turn",
        json={"schema_version": 1, "session_id": "x", "question": " "},
    ).status_code == 422
    assert client.post(
        "/v1/chat/turn",
        json={
            "schema_version": 1,
            "session_id": "x",
            "question": "policy",
            "budget": {"steps": -1, "retrievals": 1, "generations": 1},
        },
    ).status_code == 422


def test_api_loads_only_untampered_imported_snapshot(tmp_path):
    corpus = Corpus.build({"policy.md": "Returns within 18 days."})
    index = tmp_path / "policy.json"
    data = {
        "format": "aegisrag-corpus-v1",
        "snapshot": corpus.snapshot,
        "documents": {"policy.md": "Returns within 18 days."},
        "size": 512,
        "overlap": 64,
    }
    index.write_text(json.dumps(data), encoding="utf-8")
    model = tmp_path / "model.gguf"
    model.touch()
    assert load_service(index, model, model, "none").snapshot == corpus.snapshot
    data["documents"]["policy.md"] = "Changed"
    index.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        load_service(index, model, model, "none")
