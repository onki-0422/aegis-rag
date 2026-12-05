"""Offline measured benchmark over the existing authorized workflow."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from aegisrag.benchmark_contract import BenchmarkDataset
from aegisrag.contracts import AnswerResult
from aegisrag.diagnostics import code_fingerprint, code_fingerprint_kind
from aegisrag.grounded import GroundedGenerator
from aegisrag.intent import DecisionEngine, DecisionInput
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.tracing import capture_trace
from aegisrag.workflow import MockOrder, MockOrderStore, SupportWorkflow

_INTENTS = ("knowledge_qa", "order_status", "small_talk", "human_escalation", "unknown")


class _MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def _percentiles(values: list[float | None]) -> dict | None:
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return None
    return {"p50": ordered[math.ceil(.50 * len(ordered)) - 1],
            "p95": ordered[math.ceil(.95 * len(ordered)) - 1]}


def summarize_rows(rows: list[dict]) -> dict:
    """Macro F1 includes all five labels; latency uses nearest-rank percentiles."""
    if not rows:
        raise ValueError("benchmark requires at least one observation")
    macro_f1 = []
    for intent in _INTENTS:
        tp = sum(row["expected_intent"] == intent and row["predicted_intent"] == intent
                 for row in rows)
        fp = sum(row["expected_intent"] != intent and row["predicted_intent"] == intent
                 for row in rows)
        fn = sum(row["expected_intent"] == intent and row["predicted_intent"] != intent
                 for row in rows)
        macro_f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    fallback = Counter(row["fallback_reason"] for row in rows if row["fallback_reason"])
    citations = [row["citation_valid"] for row in rows
                 if row["citation_valid"] is not None]
    by_case = defaultdict(list)
    stable_fields = ("predicted_intent", "status", "reason", "order_status",
                     "task_success", "citation_valid", "support_match", "fallback_reason")
    for row in rows:
        if "case_id" in row:
            by_case[row["case_id"]].append(tuple(row[field] for field in stable_fields))
    return {
        "case_count": len(by_case) if by_case else len(rows), "observation_count": len(rows),
        "routing_accuracy": sum(row["expected_intent"] == row["predicted_intent"]
                                for row in rows) / len(rows),
        "routing_macro_f1": sum(macro_f1) / len(_INTENTS),
        "task_success_rate": sum(bool(row["task_success"]) for row in rows) / len(rows),
        "citation_valid_rate": (sum(citations) / len(citations) if citations else None),
        "escalation_misses": sum(bool(row["escalation_miss"]) for row in rows),
        "fallback_reasons": dict(sorted(fallback.items())),
        "provider_errors": fallback.get("provider_error", 0) + fallback.get("fallback_failed", 0),
        "decision_ms": _percentiles([row["decision_ms"] for row in rows]),
        "retrieval_ms": _percentiles([row.get("retrieval_ms") for row in rows]),
        "generation_ms": _percentiles([row.get("generation_ms") for row in rows]),
        "end_to_end_ms": _percentiles([row["end_to_end_ms"] for row in rows]),
        "observed_input_tokens": None,
        "observed_output_tokens": None,
        "estimated_cost_usd": None,
        "repeat_stable": all(len(set(observations)) == 1 for observations in by_case.values()),
    }


def _elapsed(events: list[dict], stage: str) -> float | None:
    return next((event["elapsed_ms"] for event in events
                 if event["stage"] == stage and event["status"] in {"finished", "failed"}), None)


def _valid_sources(result, documents: dict[str, str], events: list[dict]) -> bool:
    retrieved = next((event["metadata"].get("chunk_ids", []) for event in events
                      if event["stage"] == "retrieval" and event["status"] == "finished"), [])
    cited = next((event["metadata"].get("cited_chunk_ids", []) for event in events
                 if event["stage"] == "qa" and event["status"] == "finished"), [])
    if result.status == "answered" and (not result.sources or not cited):
        return False
    if result.status != "answered" and (result.sources or cited):
        return False
    return (set(cited) <= set(retrieved)
            and all(source.document in documents
                    and documents[source.document][source.start:source.end] == source.claim
                    for source in result.sources))


def _task_success(case: dict, result, citation_valid: bool | None) -> tuple[bool, bool | None]:
    if case["intent"] == "knowledge_qa":
        if case["expected_status"] == "abstained":
            return result.status == "abstained" and not result.sources, None
        ref = case["support"]
        match = any(source.document == ref["document"]
                    and ref["start"] <= source.start < source.end <= ref["end"]
                    for source in result.sources)
        return result.status == "answered" and citation_valid is True and match, match
    return (result.status == case["expected_status"]
            and result.reason == case["expected_reason"]
            and (case["intent"] != "order_status"
                 or result.order_status == case.get("order_status"))), None


def _write_report(output: Path, manifest: dict, rows: list[dict], traces: list[dict],
                  summary: dict) -> None:
    for name, value in (("manifest.json", manifest), ("summary.json", summary)):
        (output / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8")
    for name, values in (("rows.jsonl", rows), ("traces.jsonl", traces)):
        (output / name).write_text("".join(json.dumps(value, sort_keys=True) + "\n"
                                            for value in values), encoding="utf-8")
    with (output / "rows.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metric_lines = [
        "# Neutral benchmark run", "",
        (f"Dataset: `{manifest['dataset_id']}` · split: `{manifest['split']}` · "
         f"provider: `{manifest['provider_id']}` · repeats: {manifest['repeat_count']}"), "",
        f"Cases: {summary['case_count']} · observations: {summary['observation_count']}",
        f"Routing accuracy: {summary['routing_accuracy']:.3f}",
        f"Routing macro-F1: {summary['routing_macro_f1']:.3f}",
        f"Task success: {summary['task_success_rate']:.3f}",
        f"Citation validity: {summary['citation_valid_rate']:.3f}"
        if summary["citation_valid_rate"] is not None else "Citation validity: not measured",
        f"Escalation misses: {summary['escalation_misses']}",
        f"Decision latency P50/P95 (ms): {summary['decision_ms']}",
        f"End-to-end latency P50/P95 (ms): {summary['end_to_end_ms']}",
        "Observed tokens: not measured", "Estimated cost: not measured", "",
        "Agent-reviewed synthetic fixture only; no independent customer accuracy claim.",
    ]
    (output / "summary.md").write_text("\n".join(metric_lines) + "\n", encoding="utf-8")


def run_benchmark(dataset: BenchmarkDataset, output: Path, *, split: str = "development",
                  engine: DecisionEngine | None = None) -> dict:
    """Run each frozen case twice through catalog/workflow; keep original rows intact."""
    if split not in {"development", "validation"}:
        raise ValueError("unsupported benchmark split")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    catalog = KnowledgeCatalog(output / "catalog.sqlite")
    workspace = catalog.create_workspace("benchmark-reader")
    kb = catalog.create_knowledge_base("benchmark-reader", workspace, "Neutral benchmark")
    scope = AccessScope("benchmark-reader", workspace, kb)
    catalog.publish(scope, dataset.documents)
    if catalog.current(scope).snapshot != dataset.manifest["snapshot"]:
        raise ValueError("benchmark corpus snapshot changed")
    cases = [case for case in dataset.cases if case["split"] == split]
    if not cases:
        raise ValueError("benchmark split is empty")
    repeat_count = dataset.manifest["settings"]["repeat_count"]
    orders = [MockOrder(scope.principal, scope.workspace_id,
                        f"{case['id']}-r{repeat}", case["order_id"],
                        dataset.manifest["settings"]["order_fixture"][case["order_id"]])
              for repeat in range(1, repeat_count + 1) for case in cases
              if case.get("order_id") in dataset.manifest["settings"]["order_fixture"]]
    engine = engine or DecisionEngine()
    workflow = SupportWorkflow(catalog, engine, GroundedGenerator(_MissingModel()),
                               MockOrderStore(orders))
    provider_id = engine.primary.provider_id if engine.primary else engine.fallback.provider_id
    manifest = {
        "schema_version": 1, "run_id": uuid4().hex,
        "started_at": datetime.now(UTC).isoformat(), "dataset_id": dataset.manifest["dataset_id"],
        "dataset_sha256": hashlib.sha256(json.dumps(dataset.manifest, sort_keys=True).encode()).hexdigest(),
        "snapshot": dataset.manifest["snapshot"], "split": split,
        "provider_id": provider_id, "retrieval_strategy": "lexical", "retrieval_k": 4,
        "generator": "grounded-missing-model-extractive", "repeat_count": repeat_count,
        "code_fingerprint": code_fingerprint(), "code_fingerprint_kind": code_fingerprint_kind(),
        "usage_source": None, "price_source": None,
    }
    rows, traces = [], []
    for repeat in range(1, repeat_count + 1):
        for case in cases:
            request = DecisionInput(scope.principal, scope.workspace_id, scope.kb_id,
                                    f"{case['id']}-r{repeat}", case["question"],
                                    dataset.manifest["snapshot"])
            with capture_trace() as trace:
                result = workflow.run(request, order_id=case.get("order_id"))
            events = trace.to_wire()["events"]
            citation_valid = (_valid_sources(result, dataset.documents, events)
                              if case["intent"] == "knowledge_qa" else None)
            success, support_match = _task_success(case, result, citation_valid)
            rows.append({
                "case_id": case["id"], "split": split, "repeat": repeat,
                "expected_intent": case["intent"],
                "predicted_intent": result.decision.decision.intent,
                "attempted_provider_id": result.decision.attempted_provider_id,
                "provider_id": result.decision.provider_id,
                "fallback_reason": result.decision.fallback_reason,
                "status": result.status, "reason": result.reason,
                "order_status": result.order_status, "task_success": success,
                "citation_valid": citation_valid, "support_match": support_match,
                "escalation_miss": (case["intent"] == "human_escalation"
                                    and result.decision.decision.intent != "human_escalation"),
                "decision_ms": _elapsed(events, "decision"),
                "retrieval_ms": _elapsed(events, "retrieval"),
                "generation_ms": _elapsed(events, "generation"),
                "end_to_end_ms": _elapsed(events, "workflow"),
                "observed_input_tokens": None, "observed_output_tokens": None,
                "estimated_cost_usd": None, "trace_id": trace.trace_id,
            })
            traces.append({"case_id": case["id"], "repeat": repeat, **trace.to_wire()})
    summary = summarize_rows(rows)
    _write_report(output, manifest, rows, traces, summary)
    return {"manifest": manifest, "rows": rows, "traces": traces, "summary": summary}
