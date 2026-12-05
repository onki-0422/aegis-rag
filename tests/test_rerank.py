from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus, Hit
from aegisrag.retrieval.rerank import CandidateRerankIndex


def index(documents):
    return EvidenceIndex(Corpus.build(documents), documents)


def test_reranker_prefers_exact_product_and_preserves_document_diversity():
    documents = {
        "wrong.md": (
            "# A5 Pro address support\n"
            "A5 Pro shipping address can be changed before shipment.\n"
            "A5 Pro shipping address is locked after shipment.\n"
        ),
        "right.md": (
            "# B7 Pro address support\n"
            "B7 Pro shipping address cannot be changed once shipped.\n"
        ),
    }
    reranker = CandidateRerankIndex(index(documents), candidate_k=10)
    hits = reranker.search("Can I change my B7 Pro shipping address after shipment?", 2)
    assert hits[0].chunk.document == "right.md"
    assert {hit.chunk.document for hit in hits} == {"right.md", "wrong.md"}
    assert "exact_model" in reranker.last_selected[0].features
    assert all(
        documents[hit.chunk.document][hit.chunk.start:hit.chunk.end] == hit.chunk.text
        for hit in hits
    )


def test_reranker_keeps_shipping_condition_ahead_of_delivery_near_match():
    documents = {
        "delivered.md": "# Address changes\nAfter delivery, you may contact support about your address.\n",
        "shipped.md": "# Address changes\nOnce shipped, address changes cannot be guaranteed.\n",
    }
    reranker = CandidateRerankIndex(index(documents), candidate_k=10)
    hits = reranker.search("Can I change my address after the order ships?", 2)
    assert hits[0].chunk.document == "shipped.md"
    assert "shipping_condition" in reranker.last_selected[0].features


def test_optional_dense_hits_merge_by_evidence_id_and_snapshot():
    lexical = index({"a.md": "# Returns\nA return is available within 30 days.\n"})
    hit = lexical.search("return", 1)[0]

    class DenseStub:
        snapshot = lexical.snapshot

        def search(self, _query, _k):
            return [Hit(hit.chunk, 0.9, "dense")]

    reranker = CandidateRerankIndex(lexical, DenseStub())
    assert reranker.search("return", 1)[0].chunk.id == hit.chunk.id
    assert len(reranker.last_candidates) == 1
    assert reranker.last_candidates[0].dense_rank == 1
    assert reranker.last_candidates[0].lexical_rank == 1

    class WrongSnapshot:
        snapshot = "wrong"

    try:
        CandidateRerankIndex(lexical, WrongSnapshot())
    except ValueError as exc:
        assert "snapshot" in str(exc)
    else:
        raise AssertionError("mismatched dense snapshot was accepted")
