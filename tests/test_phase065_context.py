"""Bounded original-source context preparation from selected leaves."""

from aegisrag.grounded import extract
from aegisrag.retrieval.context import PreparedEvidenceIndex
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.hierarchy import SourceHierarchy
from aegisrag.retrieval.lexical import Corpus, Hit


class Selected:
    def __init__(self, evidence, ids):
        self.snapshot = evidence.snapshot
        self.chunks = evidence.chunks
        self.ids = ids
        self.by_id = {chunk.id: chunk for chunk in evidence.chunks}

    def search(self, query, k):
        return [Hit(self.by_id[key], 1.0, "fused") for key in self.ids[:k]]


def _setup(docs):
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    hierarchy = SourceHierarchy(evidence, docs)
    return evidence, hierarchy


def test_two_unique_siblings_merge_into_exact_original_parent():
    docs = {"library.md": "# Library\n\nA map can be renewed before its due date.\nA reservation blocks renewal.\n"}
    evidence, hierarchy = _setup(docs)
    leaves = [chunk for chunk in evidence.chunks if "renew" in chunk.text]
    assert len(leaves) == 2
    prepared = PreparedEvidenceIndex(Selected(evidence, [c.id for c in leaves]), hierarchy)
    hits = prepared.search("Can I renew a reserved map?", 4)
    assert len(hits) == 1
    assert hits[0].method == "parent_merge"
    assert hits[0].chunk.text == docs["library.md"][hits[0].chunk.start:hits[0].chunk.end]
    assert all(leaf.text in hits[0].chunk.text for leaf in leaves)


def test_neighbor_expansion_stays_in_parent_and_respects_identifier():
    docs = {"device.md": "# Devices\n\nQ7 uses USB-C for transfer.\nQ8 uses Wi-Fi for transfer.\n"}
    evidence, hierarchy = _setup(docs)
    q7 = next(chunk for chunk in evidence.chunks if "Q7 uses" in chunk.text)
    prepared = PreparedEvidenceIndex(Selected(evidence, [q7.id]), hierarchy)
    hits = prepared.search("How does Q7 transfer files?", 4)
    assert hits[0].chunk.id == q7.id
    assert "Q8" not in hits[0].chunk.text


def test_one_selected_leaf_adds_adjacent_exception_as_original_text():
    docs = {"library.md": "# Library\n\nA map may be renewed before its due date.\nIf reserved, it cannot be renewed.\n"}
    evidence, hierarchy = _setup(docs)
    renewal = next(chunk for chunk in evidence.chunks if "due date" in chunk.text)
    prepared = PreparedEvidenceIndex(Selected(evidence, [renewal.id]), hierarchy)
    hit, = prepared.search("When may I renew a map?", 4)
    assert hit.method == "neighbor_context"
    assert "If reserved, it cannot be renewed." in hit.chunk.text
    assert hit.chunk.text == docs["library.md"][hit.chunk.start:hit.chunk.end]


def test_source_and_budget_failures_are_explicit():
    docs = {"guide.md": "# Guide\n\nFirst step is recorded.\nSecond step follows.\n"}
    evidence, hierarchy = _setup(docs)
    one = evidence.chunks[0]
    wrong = SourceHierarchy(EvidenceIndex(Corpus.build({"x.md": "Other source."}),
                                                   {"x.md": "Other source."}),
                            {"x.md": "Other source."})
    try:
        PreparedEvidenceIndex(Selected(evidence, [one.id]), wrong)
    except ValueError as exc:
        assert "snapshot" in str(exc)
    else:
        raise AssertionError("cross-snapshot context accepted")
    prepared = PreparedEvidenceIndex(Selected(evidence, [one.id]), hierarchy,
                                     total_budget=5, span_budget=5)
    try:
        prepared.search("first step", 4)
    except ValueError as exc:
        assert "budget" in str(exc)
    else:
        raise AssertionError("context budget overrun accepted")


def test_money_question_cannot_use_a_duration_as_its_amount():
    docs = {"library.md": "地图册可借阅14天。"}
    evidence, _ = _setup(docs)
    hit = Hit(evidence.chunks[0], 1.0, "evidence")
    result = extract("地图册逾期罚款是多少？", [hit])
    assert result.status == "abstained"
    fee_docs = {"library.md": "地图册逾期罚款为5元。"}
    fee_evidence, _ = _setup(fee_docs)
    fee_hit = Hit(fee_evidence.chunks[0], 1.0, "evidence")
    supported = extract("地图册逾期罚款是多少？", [fee_hit])
    assert supported.status == "answered"
    assert supported.citations[0].claim == "地图册逾期罚款为5元。"


def test_condition_question_quotes_rule_and_matching_exception():
    docs = {"library.md": (
        "# Library\n\nA map may be renewed before its due date.\n"
        "If the map is reserved, it cannot be renewed.\n"
    )}
    evidence, hierarchy = _setup(docs)
    selected = Selected(evidence, [chunk.id for chunk in evidence.chunks])
    parent_hit, = PreparedEvidenceIndex(selected, hierarchy).search(
        "If the map is reserved, can it be renewed?", 4
    )
    result = extract("If the map is reserved, can it be renewed?", [parent_hit])
    assert result.status == "answered"
    assert "before its due date" in result.answer
    assert "cannot be renewed" in result.answer
    assert len(result.citations) == 2
