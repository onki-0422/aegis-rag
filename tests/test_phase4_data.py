import json
import unicodedata
from pathlib import Path

from aegisrag.retrieval.lexical import Corpus, read_documents

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "examples/synthetic-shop/policies"
ALTERNATE = ROOT / "examples/synthetic-shop/alternate"
FIXTURES = ROOT / "tests/fixtures/phase4"


def read_lines(name):
    return [json.loads(line) for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines()]


def test_synthetic_corpus_faq_and_cases_are_separate_and_locatable():
    docs = read_documents(POLICIES)
    assert len(docs) == 7
    assert all("合成示例" in text for text in docs.values())
    assert set(docs) == {
        "products.md",
        "purchase.md",
        "delivery.md",
        "returns.md",
        "refunds.md",
        "warranty.md",
        "support.md",
    }
    assert all("FAQ" not in name and "cases" not in name for name in docs)
    assert Corpus.build(docs).snapshot != Corpus.build(read_documents(ALTERNATE)).snapshot

    faq = read_lines("faq.jsonl")
    assert len(faq) == 38
    assert len({item["id"] for item in faq}) == len(faq)
    assert all(item["question"] and item["answer"] for item in faq)
    assert all(set(item["sources"]) <= set(docs) and item["sources"] for item in faq)

    cases = read_lines("cases.jsonl")
    spans = json.loads((FIXTURES / "evidence_spans.json").read_text(encoding="utf-8"))
    assert len(cases) == len(spans) == 30
    assert sum(case["split"] == "dev" for case in cases) == 10
    assert sum(case["split"] == "heldout" for case in cases) == 20
    assert len({case["id"] for case in cases}) == len(cases)
    assert {turn["q"] for case in cases for turn in case["turns"]}.isdisjoint(
        {item["question"] for item in faq}
    )
    for case, position in zip(cases, spans, strict=True):
        assert case["id"] == position["id"]
        assert len(case["turns"]) == len(position["turns"])
        source_root = ALTERNATE if case.get("corpus") == "alternate" else POLICIES
        for turn, located in zip(case["turns"], position["turns"], strict=True):
            assert turn["behavior"] in {"answer", "clarify", "insufficient"}
            assert turn["q"] and turn["contains"]
            assert len(turn["evidence"]) == len(located["sources"])
            for (document, quote), source in zip(
                turn["evidence"], located["sources"], strict=True
            ):
                text = (source_root / document).read_text(encoding="utf-8")
                text = unicodedata.normalize(
                    "NFC", text.replace("\r\n", "\n").replace("\r", "\n")
                )
                assert (document, quote) == (source["document"], source["quote"])
                assert text[source["start"] : source["end"]] == quote
