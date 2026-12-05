import json

import pytest
from fastapi.testclient import TestClient

from aegisrag import studio_local
from aegisrag.baseline import run
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.retrieval.lexical import Chunk, Hit
from aegisrag.support import SupportChain
from aegisrag.synthesis import CitedSynthesis


class Index:
    snapshot = "fixture"

    def search(self, query, k):
        texts = ["Evening entry requires a green badge.", "Badges are issued at the pier."]
        return [Hit(Chunk(str(i), f"{i}.txt", "v1", 10, 10 + len(t), t), 1.0, "dense")
                for i, t in enumerate(texts)]


class Model:
    message = "Pick up a green badge at the pier before you enter."
    proposal = json.dumps({"answer": message, "sources": [1, 2]})
    verdict = "SUPPORTED"

    def complete_turn_plan(self, prompt):
        return json.dumps({"action": "answer", "queries": [], "clarification": ""})

    def complete_cited_reply(self, prompt):
        self.draft_prompt = prompt.user
        return self.proposal

    def complete_support_verdict(self, prompt):
        self.verdict_prompt = prompt.user
        return self.verdict


def request(generations=2):
    return QueryRequest(1, "turn", "What do I bring and where do I collect it?", "conventional",
                        "fixture", "test", Budget(1 + generations, 1, generations))


def test_customer_synthesis_preserves_exact_independent_v1_evidence():
    model = Model()
    chain = SupportChain(indexes={"lexical": Index()}, generator=CitedSynthesis(model))
    reply = chain.invoke(request())
    assert reply.message == model.message and reply.result.status == "answered"
    assert reply.generations == 2 and len(reply.sources) == 2
    for source in reply.sources:
        assert source.claim == source.passage and source.end - source.start == len(source.claim)
        assert source.start == 10 and source.claim in reply.result.answer
        assert source.claim in model.draft_prompt and source.claim in model.verdict_prompt
    assert model.message in model.verdict_prompt


@pytest.mark.parametrize(("draft", "verdict", "status", "calls"), [
    ('{"answer":"","sources":[]}', "SUPPORTED", "abstained", 1),
    ('{"answer":"Uncited guess or explanation","sources":[]}', "SUPPORTED", "abstained", 1),
    ('{"answer":"Related detail","sources":[1]}', "UNSUPPORTED", "abstained", 2),
    ('{"answer":"Related detail","sources":[1]}', "SUPPORTED maybe", "abstained", 2),
    ('{"answer":"Invented","sources":[3]}', "SUPPORTED", "error", 1),
    ('{"answer":"Invented","sources":[true]}', "SUPPORTED", "error", 1),
    ('{"answer":"Invented","sources":[1,1]}', "SUPPORTED", "error", 1),
    ('not-json', "SUPPORTED", "error", 1),
])
def test_failed_draft_or_verdict_cannot_publish_wording(draft, verdict, status, calls):
    model = Model()
    model.proposal, model.verdict = draft, verdict
    result = run(request(), indexes={"lexical": Index()}, generator=CitedSynthesis(model))
    assert result.result.status == status and result.generations == calls
    assert result.result.citations == () and result.message is None


def test_budget_reserved_before_model_call():
    model = Model()
    result = run(request(1), indexes={"lexical": Index()}, generator=CitedSynthesis(model))
    assert result.result.reason == "generation_budget" and result.generations == 0
    assert not hasattr(model, "draft_prompt")


@pytest.mark.loopback_socketpair
def test_uploaded_studio_passages_reach_synthesis_and_respect_kb_scope(tmp_path, monkeypatch):
    model = Model()
    texts_seen = []

    class Encoder:
        dimension, revision, weight_sha256 = 2, "fixture", "fixture-sha"

        def encode_texts(self, texts):
            texts_seen.extend(texts)
            return [(1.0, 0.0)] * len(texts)

    monkeypatch.setattr(studio_local, "LocalE5Encoder", lambda path: Encoder())
    monkeypatch.setattr(studio_local, "LocalChat", lambda *args: model)
    token = "local-fixture-of-sufficient-length"
    client = TestClient(studio_local.create_local_app(tmp_path, token=token, executable=tmp_path,
                        model=tmp_path, device="fixture", embedding_model_dir=tmp_path))
    headers = {"Authorization": f"Bearer {token}"}
    catalog = client.get("/v1/studio/catalog", headers=headers).json()
    assert catalog["default_provider"] == "knowledge-first-v1"
    roots = [f"/v1/workspaces/{kb['workspace_id']}/knowledge-bases/{kb['kb_id']}"
             for kb in catalog["knowledge_bases"]]
    for root, name, text in [(roots[0], hit.chunk.document, hit.chunk.text)
                             for hit in Index().search("", 2)] + [(roots[1], "other.txt", "foreign secretariat")]:
        r = client.post(f"{root}/documents?name={name}&request_id={name}", headers=headers,
                        content=text.encode())
        assert r.status_code == 200
    body = {"schema_version": 1, "session_id": "s1", "question": "What do visitors need?"}
    for provider in catalog["providers"]:
        r = client.post(roots[0] + "/workflow/turn", headers=headers,
                        json={**body, "provider_id": provider})
        assert r.status_code == 200
        reply = r.json()
        assert reply["message"] == model.message and reply["reason"] == "cited_synthesis"
        assert len(reply["sources"]) == 2 and "foreign secretariat" not in model.draft_prompt
    assert texts_seen and all("foreign secretariat" not in t for t in texts_seen)
