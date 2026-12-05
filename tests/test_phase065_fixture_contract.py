"""Keep neutral Phase 06.5 labels outside the indexed source and source-aligned."""

import json
from pathlib import Path

from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus

ROOT = Path(__file__).resolve().parent / "fixtures" / "phase065"


def _check_split(split):
    folder = ROOT / split
    docs = {path.name: path.read_text(encoding="utf-8") for path in (folder / "corpus").glob("*.md")}
    assert len(docs) >= 3
    corpus = Corpus.build(docs)
    index = EvidenceIndex(corpus, docs)
    cases = [json.loads(line) for line in (folder / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(cases) >= 8
    ids = set()
    for case in cases:
        assert case["id"] not in ids
        ids.add(case["id"])
        assert set(case) == {"id", "domain", "query", "context", "tags", "required", "answer_terms"}
        assert case["query"] and isinstance(case["context"], list)
        assert ("unknown" in case["tags"]) == (not case["required"])
        assert bool(case["answer_terms"]) == bool(case["required"])
        for requirement in case["required"]:
            assert set(requirement) == {"document", "quote"}
            source = docs[requirement["document"]]
            quote = requirement["quote"]
            assert source.count(quote) == 1, case["id"]
            start = source.index(quote)
            end = start + len(quote)
            leaves = [chunk for chunk in index.chunks
                      if chunk.document == requirement["document"]
                      and chunk.start <= start and chunk.end >= end]
            assert leaves, (case["id"], requirement)
            assert all(source[leaf.start:leaf.end] == leaf.text for leaf in leaves)
    return docs, cases


def test_development_and_holdout_labels_match_source_aligned_leaf_spans():
    dev_docs, dev_cases = _check_split("dev")
    hold_docs, hold_cases = _check_split("holdout")
    final_docs, final_cases = _check_split("final")
    assert set(dev_docs).isdisjoint(hold_docs)
    assert set(dev_docs).isdisjoint(final_docs)
    assert set(hold_docs).isdisjoint(final_docs)
    assert {case["query"] for case in dev_cases}.isdisjoint(
        case["query"] for case in hold_cases
    )
    assert {case["query"] for case in dev_cases + hold_cases}.isdisjoint(
        case["query"] for case in final_cases
    )
    tags = {tag for case in dev_cases + hold_cases + final_cases for tag in case["tags"]}
    assert {"paraphrase", "identifier", "hard_negative", "negation", "condition",
            "exception", "unknown", "followup", "mixed_script", "long_context",
            "cross_lingual"} <= tags
    assert any(len(line) >= 300 for doc in dev_docs.values() for line in doc.splitlines())
    assert any(len(line) >= 300 for doc in hold_docs.values() for line in doc.splitlines())
    assert any(len(line) >= 300 for doc in final_docs.values() for line in doc.splitlines())
