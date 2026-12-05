"""Typed optional retrieval failures preserve the v1 turn contract."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aegisrag.api import create_app, load_service
from aegisrag.baseline import ExtractiveGenerator
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.conversation import ConversationService
from aegisrag.demo_config import retrieval_args
from aegisrag.retrieval.context import PreparedEvidenceIndex
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.hierarchy import SourceHierarchy
from aegisrag.retrieval.hybrid import HybridEvidenceIndex
from aegisrag.retrieval.lexical import Corpus, Hit
from aegisrag.retrieval.model_rerank import CrossEncoderEvidenceIndex
from aegisrag.support import SupportChain


class Encoder:
    dimension = 2

    def __init__(self, failure=None):
        self.failure = failure

    def encode_texts(self, texts):
        if texts and texts[0].startswith("query: ") and self.failure:
            raise self.failure
        return [(1.0, 0.0) for _ in texts]


class Scorer:
    revision = "fixture-revision"
    weight_sha256 = "fixture-sha"

    def score_pairs(self, query, passages):
        raise RuntimeError("batch failed")


def _request(snapshot):
    return QueryRequest(1, "neutral-turn", "How long can I borrow the map?",
                        "conventional", snapshot, "fixture", Budget(2, 1, 1))


def test_dense_timeout_and_reranker_error_are_typed():
    docs = {"guide.md": "A map can be borrowed for fourteen days."}
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    timeout = HybridEvidenceIndex(evidence, Encoder(TimeoutError("query timeout")),
                                  model_revision="fixture-revision",
                                  model_sha256="fixture-sha", dimension=2)
    response = SupportChain(indexes={"hybrid": timeout}, generator=ExtractiveGenerator(),
                            strategy="hybrid").invoke(_request(evidence.snapshot))
    assert response.result.status == "error"
    assert response.result.reason == "provider_timeout"
    assert response.retrieval_passes == 1 and not response.sources

    normal = HybridEvidenceIndex(evidence, Encoder(), model_revision="fixture-revision",
                                 model_sha256="fixture-sha", dimension=2)
    rerank = CrossEncoderEvidenceIndex(normal, Scorer())
    response = SupportChain(indexes={"hybrid_rerank": rerank},
                            generator=ExtractiveGenerator(), strategy="hybrid_rerank").invoke(
                                _request(evidence.snapshot)
                            )
    assert response.result.status == "error"
    assert response.result.reason == "provider_failed"
    assert response.retrieval_passes == 1 and not response.sources


def test_context_budget_has_its_own_typed_error():
    docs = {"guide.md": "A map can be borrowed for fourteen days."}
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    hierarchy = SourceHierarchy(evidence, docs)

    class Selected:
        snapshot = evidence.snapshot
        chunks = evidence.chunks

        def search(self, query, k):
            return [Hit(evidence.chunks[0], 1.0, "evidence")]

    prepared = PreparedEvidenceIndex(Selected(), hierarchy, span_budget=5, total_budget=5)
    response = SupportChain(indexes={"lexical": prepared},
                            generator=ExtractiveGenerator()).invoke(_request(evidence.snapshot))
    assert response.result.status == "error"
    assert response.result.reason == "context_budget"
    assert response.retrieval_passes == 1 and not response.sources


def test_hybrid_startup_requires_local_model_directory(tmp_path: Path):
    docs = {"guide.md": "A map can be borrowed for fourteen days."}
    corpus = Corpus.build(docs)
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"format": "aegisrag-corpus-v1",
                                    "documents": docs, "size": 512, "overlap": 64,
                                    "snapshot": corpus.snapshot}), encoding="utf-8")
    with pytest.raises(ValueError, match="embedding-model-dir"):
        load_service(snapshot, Path("unused"), Path("unused"), "CPU",
                     retrieval_strategy="hybrid")


def test_empty_hybrid_corpus_abstains_without_generation():
    evidence = EvidenceIndex(Corpus.build({}), {})
    hybrid = HybridEvidenceIndex(evidence, Encoder(), model_revision="fixture-revision",
                                 model_sha256="fixture-sha", dimension=2)
    response = SupportChain(indexes={"hybrid": hybrid}, generator=ExtractiveGenerator(),
                            strategy="hybrid").invoke(_request(evidence.snapshot))
    assert response.result.status == "abstained"
    assert response.result.reason == "no_evidence"
    assert response.retrieval_passes == 1 and response.generations == 0


@pytest.mark.loopback_socketpair
def test_optional_hybrid_http_preserves_session_isolation_reset_and_auth():
    docs = {"library.md": "地图册可借阅14天。\n地图册到期前可续借一次。"}
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    hybrid = HybridEvidenceIndex(evidence, Encoder(), model_revision="fixture-revision",
                                 model_sha256="fixture-sha", dimension=2)
    service = ConversationService(SupportChain(indexes={"hybrid": hybrid},
                                               generator=ExtractiveGenerator(),
                                               strategy="hybrid", k=2))
    client = TestClient(create_app(service, access_token="neutral-secret", diagnostics=True))
    assert client.get("/health/ready").status_code == 401
    headers = {"Authorization": "Bearer neutral-secret"}

    def turn(session, question):
        result = client.post("/v1/chat/turn", headers=headers,
                             json={"schema_version": 1, "session_id": session,
                                   "question": question})
        assert result.status_code == 200
        return result.json()

    first = turn("caller-a", "地图册能借多久？")
    assert first["retrieval_passes"] == 1 and first["snapshot"] == evidence.snapshot
    assert all(source["claim"] == docs[source["document"]][source["start"]:source["end"]]
               for source in first["sources"])
    isolated = turn("caller-b", "那它还能续借吗？")
    assert isolated["reason"] == "missing_context" and isolated["retrieval_passes"] == 0
    followed = turn("caller-a", "那它还能续借吗？")
    assert "地图册" in followed["resolved_query"] and followed["retrieval_passes"] == 1
    reset = client.post("/v1/chat/reset", headers=headers,
                        json={"schema_version": 1, "session_id": "caller-a"})
    assert reset.status_code == 200 and reset.json()["reset"]
    assert turn("caller-a", "那它还能续借吗？")["reason"] == "missing_context"
    invalid = client.post("/v1/chat/turn", headers=headers,
                          json={"schema_version": 1, "session_id": "caller-a",
                                "question": "地图册？", "unexpected": True})
    assert invalid.status_code == 422


def test_local_demo_passes_only_explicit_optional_retrieval_config():
    assert retrieval_args({}, lambda name: Path(name)) == []
    config = {"retrieval_strategy": "hybrid-rerank", "embedding_model": "e5",
              "cross_encoder_model": "ce", "source_context": True,
              "rerank_fallback": True}
    assert retrieval_args(config, lambda name: Path(config[name])) == [
        "--retrieval-strategy", "hybrid-rerank", "--embedding-model-dir", "e5",
        "--cross-encoder-model-dir", "ce", "--source-context", "--rerank-fallback",
    ]
    with pytest.raises(ValueError, match="embedding_model"):
        retrieval_args({"retrieval_strategy": "hybrid"}, lambda name: Path(name))
