import csv
import json
from pathlib import Path

import pytest

from aegisrag.benchmark import run_benchmark, summarize_rows
from aegisrag.benchmark_contract import load_dataset

FIXTURE = Path(__file__).parent / "fixtures" / "phase10" / "benchmark_v1"


def test_metric_formulas_count_errors_and_preserve_unavailable_values():
    rows = [
        {"expected_intent": "knowledge_qa", "predicted_intent": "knowledge_qa",
         "task_success": True, "citation_valid": True, "escalation_miss": False,
         "fallback_reason": None, "decision_ms": 10.0, "end_to_end_ms": 20.0,
         "observed_input_tokens": None, "observed_output_tokens": None,
         "estimated_cost_usd": None},
        {"expected_intent": "human_escalation", "predicted_intent": "unknown",
         "task_success": False, "citation_valid": None, "escalation_miss": True,
         "fallback_reason": "provider_error", "decision_ms": 30.0, "end_to_end_ms": 40.0,
         "observed_input_tokens": None, "observed_output_tokens": None,
         "estimated_cost_usd": None},
    ]
    result = summarize_rows(rows)
    assert result["routing_accuracy"] == 0.5
    assert result["routing_macro_f1"] == 0.2  # five finite labels, absent labels score zero
    assert result["task_success_rate"] == 0.5
    assert result["escalation_misses"] == 1
    assert result["decision_ms"] == {"p50": 10.0, "p95": 30.0}
    assert result["end_to_end_ms"] == {"p50": 20.0, "p95": 40.0}
    assert result["fallback_reasons"] == {"provider_error": 1}
    assert result["observed_input_tokens"] is None
    assert result["estimated_cost_usd"] is None


def test_offline_development_run_repeats_and_exports_without_invented_usage(tmp_path):
    output = tmp_path / "run"
    dataset = load_dataset(FIXTURE)
    report = run_benchmark(dataset, output, split="development")
    assert report["manifest"]["dataset_id"] == "neutral-benchmark-v1"
    assert report["manifest"]["snapshot"] == dataset.manifest["snapshot"]
    assert report["manifest"]["repeat_count"] == 2
    assert len(report["rows"]) == 24
    assert report["summary"]["case_count"] == 12
    assert report["summary"]["repeat_stable"] is True
    assert all(row["observed_input_tokens"] is None and row["estimated_cost_usd"] is None
               for row in report["rows"])
    assert all(row["citation_valid"] is True for row in report["rows"]
               if row["expected_intent"] == "knowledge_qa")
    stored = [json.loads(line) for line in (output / "rows.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert stored == report["rows"]
    assert json.loads((output / "summary.json").read_text(encoding="utf-8")) == report["summary"]
    with (output / "rows.csv").open(encoding="utf-8", newline="") as source:
        csv_rows = list(csv.DictReader(source))
    assert len(csv_rows) == 24 and csv_rows[0]["estimated_cost_usd"] == ""
    assert "not measured" in (output / "summary.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_benchmark(dataset, output, split="development")
