import json

import pytest
from fastapi.testclient import TestClient

from aegisrag.benchmark import summarize_rows
from aegisrag.benchmark_store import BenchmarkRegistry, IncompatibleRuns
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.studio_api import create_catalog_app


def _report(path, run_id, provider_id, snapshot):
    path.mkdir()
    row = {"case_id": "DEV-S01", "repeat": 1, "expected_intent": "small_talk",
           "predicted_intent": "small_talk", "status": "answered", "reason": "small_talk",
           "order_status": None, "task_success": True, "citation_valid": None,
           "support_match": None, "escalation_miss": False, "fallback_reason": None,
           "decision_ms": 1.0, "end_to_end_ms": 2.0,
           "observed_input_tokens": None, "observed_output_tokens": None,
           "estimated_cost_usd": None}
    manifest = {"schema_version": 1, "run_id": run_id, "dataset_id": "neutral-benchmark-v1",
                "dataset_sha256": "a" * 64, "snapshot": snapshot, "split": "development",
                "provider_id": provider_id, "retrieval_strategy": "lexical", "retrieval_k": 4,
                "generator": "grounded-missing-model-extractive", "repeat_count": 1,
                "started_at": "2026-11-16T00:00:00+00:00", "code_fingerprint": "b" * 64}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (path / "summary.json").write_text(json.dumps(summarize_rows([row])), encoding="utf-8")
    (path / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (path / "traces.jsonl").write_text(json.dumps({"case_id": "DEV-S01", "events": []}) + "\n",
                                        encoding="utf-8")


@pytest.mark.loopback_socketpair
def test_scoped_lab_history_comparison_and_labeled_exports_survive_restart(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guide")
    scope = AccessScope("reader", workspace, kb)
    other_workspace = catalog.create_workspace("other")
    other_kb = catalog.create_knowledge_base("other", other_workspace, "Other")
    first, second = "1" * 32, "2" * 32
    _report(tmp_path / "run-a", first, "rules-v1", "c" * 64)
    _report(tmp_path / "run-b", second, "local-fixture-v1", "c" * 64)
    registry_path = tmp_path / "registry.sqlite"
    registry = BenchmarkRegistry(registry_path)
    registry.register(scope, tmp_path / "run-a", kind="measured")
    registry.register(scope, tmp_path / "run-b", kind="demo")
    client = TestClient(create_catalog_app(catalog, {"read-token": "reader",
                                                    "other-token": "other"},
                                           benchmark_registry=registry))
    root = f"/v1/workspaces/{workspace}/knowledge-bases/{kb}/benchmarks"
    own = {"Authorization": "Bearer read-token"}
    history = client.get(root, headers=own)
    assert history.status_code == 200 and len(history.json()["runs"]) == 2
    assert {item["kind"] for item in history.json()["runs"]} == {"MEASURED", "DEMO DATA"}
    comparison = client.get(f"{root}/compare?left_id={first}&right_id={second}", headers=own)
    assert comparison.status_code == 200
    assert comparison.json()["left"]["kind"] == "MEASURED"
    assert comparison.json()["right"]["kind"] == "DEMO DATA"
    assert "MEASURED" in client.get(f"{root}/{first}/export?format=csv", headers=own).text
    assert "DEMO DATA" in client.get(f"{root}/{second}/export?format=md", headers=own).text
    assert client.get(f"{root}/{first}/export?format=json", headers=own).json()["kind"] == "MEASURED"
    assert "Benchmark Lab" in client.get("/studio").text

    reopened = TestClient(create_catalog_app(KnowledgeCatalog(catalog.path),
                                             {"read-token": "reader", "other-token": "other"},
                                             benchmark_registry=BenchmarkRegistry(registry_path)))
    assert len(reopened.get(root, headers=own).json()["runs"]) == 2
    other_owned_kb = catalog.create_knowledge_base("reader", workspace, "Another")
    other_owned_root = f"/v1/workspaces/{workspace}/knowledge-bases/{other_owned_kb}/benchmarks"
    assert client.get(f"{other_owned_root}/{first}", headers=own).status_code == 404
    foreign_root = f"/v1/workspaces/{other_workspace}/knowledge-bases/{other_kb}/benchmarks"
    assert client.get(foreign_root, headers=own).status_code == 404
    assert client.get(root, headers={"Authorization": "Bearer other-token"}).status_code == 404
    assert client.get(root).status_code == 401


@pytest.mark.loopback_socketpair
def test_comparison_rejects_changed_snapshot_or_dataset_config(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guide")
    scope = AccessScope("reader", workspace, kb)
    first, second = "1" * 32, "2" * 32
    _report(tmp_path / "run-a", first, "rules-v1", "c" * 64)
    _report(tmp_path / "run-b", second, "local-fixture-v1", "d" * 64)
    registry = BenchmarkRegistry(tmp_path / "registry.sqlite")
    registry.register(scope, tmp_path / "run-a", kind="measured")
    registry.register(scope, tmp_path / "run-b", kind="measured")
    with pytest.raises(IncompatibleRuns):
        registry.compare(scope, first, second)
    client = TestClient(create_catalog_app(catalog, {"read-token": "reader"},
                                           benchmark_registry=registry))
    root = f"/v1/workspaces/{workspace}/knowledge-bases/{kb}/benchmarks"
    assert client.get(f"{root}/compare?left_id={first}&right_id={second}",
                      headers={"Authorization": "Bearer read-token"}).status_code == 409


def test_comparison_rejects_mismatched_case_ids_even_with_same_manifest(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guide")
    scope = AccessScope("reader", workspace, kb)
    first, second = "1" * 32, "2" * 32
    _report(tmp_path / "run-a", first, "rules-v1", "c" * 64)
    _report(tmp_path / "run-b", second, "fixture-v1", "c" * 64)
    row_path = tmp_path / "run-b" / "rows.jsonl"
    row = json.loads(row_path.read_text(encoding="utf-8"))
    row["case_id"] = "DEV-S99"
    row_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    trace_path = tmp_path / "run-b" / "traces.jsonl"
    trace_path.write_text(json.dumps({"case_id": "DEV-S99", "events": []}) + "\n",
                          encoding="utf-8")
    registry = BenchmarkRegistry(tmp_path / "registry.sqlite")
    registry.register(scope, tmp_path / "run-a", kind="measured")
    registry.register(scope, tmp_path / "run-b", kind="measured")
    with pytest.raises(IncompatibleRuns):
        registry.compare(scope, first, second)
