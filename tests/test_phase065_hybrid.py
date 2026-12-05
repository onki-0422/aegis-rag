"""Neutral source-aligned hybrid retrieval contracts."""

from aegisrag.baseline import ExtractiveGenerator
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.hybrid import HybridEvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.support import SupportChain


class FixedEncoder:
    dimension = 3

    def encode_texts(self, texts):
        vectors = []
        for text in texts:
            if "地图册" in text:
                vectors.append((1.0, 0.0, 0.0))
            elif "扫描器" in text:
                vectors.append((0.0, 1.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 1.0))
        return vectors


def test_hybrid_uses_same_evidence_leaf_ids_and_two_bounded_lanes():
    docs = {
        "library.md": "# 图书馆\n地图册可借阅14天。\n",
        "device.md": "# 设备\nQ7 扫描器使用 USB-C。\n",
        "other.md": "# 说明\n大厅每周开放五天。\n",
    }
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    hybrid = HybridEvidenceIndex(evidence, FixedEncoder(), model_revision="test-revision",
                                 model_sha256="test-hash", dimension=3)
    assert hybrid.snapshot == evidence.snapshot
    assert {chunk.id for chunk in hybrid.chunks} == {chunk.id for chunk in evidence.chunks}
    hits = hybrid.search("扫描器怎么连接？", 2)
    assert hits[0].chunk.document == "device.md"
    assert len({hit.chunk.id for hit in hits}) == len(hits)
    assert all(hit.chunk.text == docs[hit.chunk.document][hit.chunk.start:hit.chunk.end]
               for hit in hits)
    assert hybrid.last_lanes["lexical"] and hybrid.last_lanes["dense"]
    assert hybrid.manifest["snapshot"] == evidence.snapshot
    assert hybrid.manifest["model_revision"] == "test-revision"
    chain = SupportChain(indexes={"hybrid": hybrid}, generator=ExtractiveGenerator(),
                         strategy="hybrid", k=2)
    answer = chain.invoke(QueryRequest(1, "turn-1", "扫描器怎么连接？", "conventional",
                                       evidence.snapshot, "test", Budget(2, 1, 1)))
    assert answer.result.status == "answered"
    assert answer.retrieval_passes == 1
    assert answer.sources[0].passage == docs[answer.sources[0].document][
        answer.sources[0].start:answer.sources[0].end
    ]


def test_hybrid_rejects_bad_embedding_dimension():
    docs = {"library.md": "地图册可借阅14天。"}
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    try:
        HybridEvidenceIndex(evidence, FixedEncoder(), model_revision="test-revision",
                            model_sha256="test-hash", dimension=384)
    except ValueError as exc:
        assert "dimension" in str(exc)
    else:
        raise AssertionError("dimension mismatch accepted")


def test_hybrid_rejects_derived_manifest_mismatch():
    docs = {"library.md": "地图册可借阅14天。"}
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    try:
        HybridEvidenceIndex(evidence, FixedEncoder(), model_revision="test-revision",
                            model_sha256="test-hash", dimension=3,
                            expected_fingerprint="prior-snapshot")
    except ValueError as exc:
        assert "rebuild explicitly" in str(exc)
    else:
        raise AssertionError("derived index mismatch accepted")
