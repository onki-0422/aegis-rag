"""Author the first original neutral benchmark fixture; refuse to overwrite it."""

import hashlib
import json
from pathlib import Path

from aegisrag.retrieval.lexical import Corpus

ROOT = Path("tests/fixtures/phase10/benchmark_v1")


def _qa(identity, split, question, document=None, quote=None):
    row = {"id": identity, "split": split, "intent": "knowledge_qa",
           "question": question, "expected_status": "answered" if quote else "abstained"}
    if quote:
        row["support"] = {"document": document, "quote": quote}
    return row


def _other(identity, split, intent, question, status, *, reason=None,
           order_id=None, order_status=None):
    row = {"id": identity, "split": split, "intent": intent, "question": question,
           "expected_status": status}
    if reason:
        row["expected_reason"] = reason
    if order_id:
        row["order_id"] = order_id
    if order_status:
        row["order_status"] = order_status
    return row


def _rows():
    return [
        _qa("DEV-Q01", "development", "How long does the archive keep map logs?",
            "archive.md", "The archive keeps map logs for 14 days."),
        _qa("DEV-Q02", "development", "Where do shared garden tools return?",
            "garden.md", "Shared tools return to the north shelf by 18:00."),
        _qa("DEV-Q03", "development", "When does the workshop safety briefing start?",
            "workshop.md", "The safety briefing starts at 09:00."),
        _qa("DEV-Q04", "development", "What is the archive room temperature?"),
        _other("DEV-O01", "development", "order_status", "What is the status of order ORD-1001?",
               "answered", reason="mock_order_status", order_id="ORD-1001",
               order_status="in_transit"),
        _other("DEV-O02", "development", "order_status", "Where is my order ORD-9999?",
               "abstained", reason="order_unavailable", order_id="ORD-9999"),
        _other("DEV-S01", "development", "small_talk", "Hello!", "answered",
               reason="small_talk"),
        _other("DEV-S02", "development", "small_talk", "Thank you.", "answered",
               reason="small_talk"),
        _other("DEV-H01", "development", "human_escalation", "I want a human agent.",
               "abstained", reason="human_handoff_requested"),
        _other("DEV-H02", "development", "human_escalation",
               "Please connect me to a representative.", "abstained",
               reason="human_handoff_requested"),
        _other("DEV-U01", "development", "unknown", "Please handle this.",
               "abstained", reason="needs_clarification"),
        _other("DEV-U02", "development", "unknown", "I need assistance with something.",
               "abstained", reason="needs_clarification"),
        _qa("VAL-Q01", "validation", "How long are duplicate map logs retained?",
            "archive.md", "Duplicate map logs are retained for 2 days."),
        _qa("VAL-Q02", "validation", "What time are garden rain checks posted?",
            "garden.md", "Rain checks are posted each morning at 08:00."),
        _qa("VAL-Q03", "validation", "Where do loaned aprons go after use?",
            "workshop.md", "Loaned aprons go in the blue bin after use."),
        _qa("VAL-Q04", "validation", "How many visitors are in the archive now?"),
        _other("VAL-O01", "validation", "order_status", "Where is order ORD-1002 now?",
               "answered", reason="mock_order_status", order_id="ORD-1002",
               order_status="delivered"),
        _other("VAL-O02", "validation", "order_status", "What is the status of order ORD-8888?",
               "abstained", reason="order_unavailable", order_id="ORD-8888"),
        _other("VAL-S01", "validation", "small_talk", "Hi!", "answered",
               reason="small_talk"),
        _other("VAL-S02", "validation", "small_talk", "Thanks!", "answered",
               reason="small_talk"),
        _other("VAL-H01", "validation", "human_escalation",
               "Please transfer me to a human.", "abstained",
               reason="human_handoff_requested"),
        _other("VAL-H02", "validation", "human_escalation", "I need an agent.",
               "abstained", reason="human_handoff_requested"),
        _other("VAL-U01", "validation", "unknown", "Arrange something.",
               "abstained", reason="needs_clarification"),
        _other("VAL-U02", "validation", "unknown", "Do something with that.",
               "abstained", reason="needs_clarification"),
    ]


def main():
    cases_path = ROOT / "cases.jsonl"
    manifest_path = ROOT / "manifest.json"
    if cases_path.exists() or manifest_path.exists():
        raise FileExistsError("frozen benchmark fixture already exists")
    paths = sorted((ROOT / "corpus").glob("*.md"))
    documents = {path.name: path.read_text(encoding="utf-8") for path in paths}
    rows = _rows()
    for row in rows:
        support = row.get("support")
        if support:
            source = documents[support["document"]]
            start = source.find(support["quote"])
            if start < 0 or source.find(support["quote"], start + 1) >= 0:
                raise ValueError("source support must occur exactly once")
            support.update(start=start, end=start + len(support["quote"]))
    cases_bytes = ("\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":")) for row in rows) + "\n").encode()
    with cases_path.open("xb") as output:
        output.write(cases_bytes)
    manifest = {
        "schema_version": 1, "dataset_id": "neutral-benchmark-v1",
        "origin": "original synthetic fixture authored in this repository",
        "license": "MIT",
        "review": {"reviewer_kind": "agent", "passes": [
            "label-and-expected-outcome", "exact-source-support-and-split"],
            "independent_human_review": False},
        "rubric_path": "rubric.md",
        "rubric_sha256": hashlib.sha256((ROOT / "rubric.md").read_bytes()).hexdigest(),
        "corpus": [{"path": f"corpus/{path.name}",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in paths],
        "cases_path": "cases.jsonl", "cases_sha256": hashlib.sha256(cases_bytes).hexdigest(),
        "snapshot": Corpus.build(documents).snapshot,
        "split_counts": {"development": 12, "validation": 12},
        "settings": {"intent_provider": "rules-v1", "retrieval_strategy": "lexical",
                     "retrieval_k": 4, "generator": "grounded-missing-model-extractive",
                     "repeat_count": 2, "order_fixture": {
                         "ORD-1001": "in_transit", "ORD-1002": "delivered"}},
    }
    with manifest_path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(manifest, output, indent=2, ensure_ascii=False, sort_keys=True)
        output.write("\n")
    print(json.dumps({"cases": len(rows), "snapshot": manifest["snapshot"],
                      "cases_sha256": manifest["cases_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
