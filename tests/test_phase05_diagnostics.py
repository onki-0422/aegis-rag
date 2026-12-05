import json
from pathlib import Path

import pytest

from aegisrag.diagnostics import (
    AbstainingModel,
    evaluate,
    load_cases,
    redact,
)
from aegisrag.retrieval.lexical import read_documents

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "examples/synthetic-shop/policies"
CASES = ROOT / "tests/fixtures/phase05/diagnostic.jsonl"


def test_diagnostic_fixture_keeps_all_turns_and_exact_evidence():
    documents = read_documents(CORPUS)
    cases = load_cases(CASES, documents)
    records, summary = evaluate(cases, documents, AbstainingModel())
    assert summary["total_turns"] == 3
    assert summary["passed_reference_checks"] == 3
    assert summary["reference_correct_answers"] == 1
    assert summary["reference_correct_abstentions"] == 2
    assert summary["reference_wrong_answers"] == 0
    assert summary["reference_wrong_abstentions"] == 0
    assert {record["status"] for record in records} == {"answered", "abstained"}
    assert records[0]["candidates"] and records[0]["selected_evidence"]
    assert records[1]["reason"] == "missing_context" and not records[1]["candidates"]
    assert all(record["support_decisions"]["semantic_support"] == "not_evaluated" for record in records)


def test_diagnostic_rejects_bad_labels_and_redacts_sensitive_text(tmp_path):
    documents = read_documents(CORPUS)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({
        "id": "bad", "turns": [{"q": "question", "behavior": "answer",
                             "contains": [], "evidence": [["products.md", "invented policy"]]}]
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="absent from the corpus"):
        load_cases(bad, documents)
    text = "write to a@example.org or +1 202 555 0123; https://example.org/x?auth_token=secret"
    cleaned = redact(text)
    assert "secret" not in cleaned and "a@example.org" not in cleaned
    assert "202 555" not in cleaned


def test_frozen_label_adapter_and_trace_never_emit_secret_query(tmp_path):
    documents = read_documents(CORPUS)
    legacy = tmp_path / "pilot.json"
    source = documents["products.md"]
    span = "不含充电头"
    start = source.index(span)
    legacy.write_text(json.dumps([{
        "id": "pilot-like", "question": "L2 阅读灯的盒子里有没有充电头？",
        "expected_behavior": "answer", "expected_contains": "older wording",
        "accepted_alternatives": [{"text": span}],
        "source": "products.md", "start": start, "end": start + len(span),
    }], ensure_ascii=False), encoding="utf-8")
    cases = load_cases(legacy, documents)
    _records, summary = evaluate(cases, documents, AbstainingModel())
    assert summary["passed_reference_checks"] == 1
    secret_cases = [{"id": "secret", "turns": [{
        "q": "库存见 https://example.org/x?auth_token=private123；请联系 a@example.org",
        "behavior": "abstain", "contains": [], "evidence": [],
    }]}]
    secret_records, _ = evaluate(secret_cases, documents, AbstainingModel())
    assert "private123" not in json.dumps(secret_records, ensure_ascii=False)
    assert "a@example.org" not in json.dumps(secret_records, ensure_ascii=False)


def test_diagnostic_case_can_check_cross_session_isolation():
    documents = read_documents(CORPUS)
    cases = [{"id": "isolation", "turns": [
        {"session_id": "buyer-a", "q": "L2 阅读灯的盒子里有没有充电头？",
         "behavior": "answer", "contains": ["不含充电头"],
         "evidence": [["products.md", "不含充电头"]]},
        {"session_id": "buyer-b", "q": "它的保修期呢？", "behavior": "clarify",
         "contains": ["请说明"], "evidence": []},
    ]}]
    records, summary = evaluate(cases, documents, AbstainingModel())
    assert summary["passed_reference_checks"] == 2
    assert records[0]["session_id"] == "buyer-a"
    assert records[1]["session_id"] == "buyer-b"
    assert records[1]["reason"] == "missing_context"
