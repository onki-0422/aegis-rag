"""Bounded Cross-Encoder ranking after fused source-aligned recall."""

import math

from aegisrag.retrieval.lexical import Chunk, Hit
from aegisrag.retrieval.model_rerank import CrossEncoderEvidenceIndex


class Candidates:
    snapshot = "neutral-snapshot"
    chunks = (
        Chunk("a", "device.md", "r1", 0, 20, "R4 不支持无线连接。"),
        Chunk("b", "device.md", "r1", 21, 40, "R5 支持无线连接。"),
    )

    def __init__(self):
        self.manifest = {"fingerprint": "neutral-fused"}

    def search_candidates(self, query, k):
        assert k == 20
        return [Hit(self.chunks[1], 0.03, "fused"),
                Hit(self.chunks[0], 0.02, "fused")]


class Scorer:
    revision = "neutral-revision"
    weight_sha256 = "neutral-weights"

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def score_pairs(self, query, passages):
        self.calls.append((query, passages))
        if isinstance(self.scores, Exception):
            raise self.scores
        return self.scores


def test_reranker_reorders_candidates_without_changing_source_spans():
    scorer = Scorer([0.1, 2.0])
    index = CrossEncoderEvidenceIndex(Candidates(), scorer)
    hits = index.search("R4 可以无线连接吗？", 2)
    assert [hit.chunk.id for hit in hits] == ["a", "b"]
    assert [hit.method for hit in hits] == ["cross_encoder", "cross_encoder"]
    assert scorer.calls[0][0] == "R4 可以无线连接吗？"
    assert index.last_rerank["fused"] == ["b", "a"]
    assert index.last_rerank["selected"] == ["a", "b"]
    assert index.snapshot == "neutral-snapshot"


def test_reranker_rejects_bad_scores_and_requires_explicit_fallback():
    scorer = Scorer([math.nan, 1.0])
    index = CrossEncoderEvidenceIndex(Candidates(), scorer)
    try:
        index.search("R4 可以无线连接吗？", 2)
    except ValueError as exc:
        assert "score" in str(exc)
    else:
        raise AssertionError("non-finite score accepted")
    fallback = CrossEncoderEvidenceIndex(Candidates(), scorer, allow_fallback=True)
    hits = fallback.search("R4 可以无线连接吗？", 2)
    assert [hit.chunk.id for hit in hits] == ["b", "a"]
    assert fallback.last_rerank["actual"] == "hybrid"
    assert fallback.last_rerank["reason"] == "invalid_rerank_score"


def test_reranker_timeout_and_overlimit_have_explicit_degradation():
    for error, reason in ((TimeoutError("late batch"), "rerank_timeout"),
                          (ValueError("reranker pair exceeds 512 token limit"),
                           "rerank_input_limit")):
        index = CrossEncoderEvidenceIndex(Candidates(), Scorer(error), allow_fallback=True)
        assert [hit.chunk.id for hit in index.search("R4?", 2)] == ["b", "a"]
        assert index.last_rerank["reason"] == reason
