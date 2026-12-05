"""Fresh local Studio entry and restart without credentials or network providers."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aegisrag import studio_local
from aegisrag.benchmark_store import BenchmarkRegistry
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.studio_local import create_local_app


@pytest.mark.loopback_socketpair
def test_fresh_local_studio_upload_trace_benchmark_and_restart(tmp_path):
    root = tmp_path / "local"
    token = "fixture-token-with-enough-length"
    app = create_local_app(root, token=token, sample_benchmark=True)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"}
    catalog = client.get("/v1/studio/catalog", headers=headers).json()["knowledge_bases"]
    assert {kb["name"] for kb in catalog} == {
        "Synthetic shop", "University helpdesk", "Neutral benchmark"}
    shop = next(kb for kb in catalog if kb["name"] == "Synthetic shop")
    benchmark = next(kb for kb in catalog if kb["name"] == "Neutral benchmark")
    root_url = f"/v1/workspaces/{shop['workspace_id']}/knowledge-bases/{shop['kb_id']}"
    response = client.post(f"{root_url}/documents?name=lantern.md&request_id=fresh-upload",
                           headers=headers, content=b"Lantern uses a blue cable.\n")
    assert response.status_code == 200 and response.json()["status"] == "ready"
    turn = client.post(f"{root_url}/workflow/stream", headers=headers,
                       json={"schema_version": 1, "session_id": "first",
                             "question": "What cable does the lantern use?"})
    assert turn.status_code == 200
    assert "blue cable" in turn.text and "event: trace" in turn.text
    trace_id = next(line.removeprefix('data: {"schema_version":1,"trace_id":"')[:32]
                    for line in turn.text.splitlines() if line.startswith('data: {"schema_version"'))
    assert client.get(f"{root_url}/traces/{trace_id}", headers=headers).status_code == 200
    shop_source = (Path(__file__).resolve().parents[1] /
                   "examples/shop/corpus/shipping.txt").read_bytes()
    shop_upload = client.post(f"{root_url}/documents?name=shipping.txt&request_id=shop-example",
                              headers=headers, content=shop_source)
    assert shop_upload.json()["status"] == "ready"
    shop_answer = client.post(f"{root_url}/workflow/stream", headers=headers,
                              json={"schema_version": 1, "session_id": "shop-example",
                                    "question": "When do standard orders ship?"})
    assert shop_answer.status_code == 200 and "2 business days" in shop_answer.text
    bench_url = (f"/v1/workspaces/{benchmark['workspace_id']}"
                 f"/knowledge-bases/{benchmark['kb_id']}/benchmarks")
    runs = client.get(bench_url, headers=headers).json()["runs"]
    assert len(runs) == 1 and runs[0]["kind"] == "MEASURED"
    assert runs[0]["manifest"]["split"] == "development"
    run_id = runs[0]["manifest"]["run_id"]
    assert "MEASURED" in client.get(f"{bench_url}/{run_id}/export?format=csv",
                                    headers=headers).text
    assert token not in "".join(p.read_text(encoding="utf-8", errors="ignore")
                                for p in root.glob("*.json"))
    restarted = TestClient(create_local_app(root, token=token, sample_benchmark=True))
    assert restarted.get("/v1/studio/catalog", headers=headers).json()["knowledge_bases"] == (
        client.get("/v1/studio/catalog", headers=headers).json()["knowledge_bases"])
    assert len(restarted.get(bench_url, headers=headers).json()["runs"]) == 1


@pytest.mark.parametrize("legacy_partial", [False, True])
def test_sample_recovers_partial_report_and_reuses_completion(tmp_path, monkeypatch,
                                                          legacy_partial):
    root = tmp_path / "local"
    token = "fixture-token-with-enough-length"
    partial_bytes = b'{"run_id":'

    def interrupt_report(dataset, output, *, split):
        assert split == "development"
        output.mkdir()
        (output / "manifest.json").write_bytes(partial_bytes)
        raise RuntimeError("interrupted report write")

    if legacy_partial:
        output = root / "benchmark-development"
        output.mkdir(parents=True)
        (output / "manifest.json").write_bytes(partial_bytes)
    else:
        with monkeypatch.context() as patch:
            patch.setattr(studio_local, "run_benchmark", interrupt_report)
            with pytest.raises(RuntimeError, match="interrupted report write"):
                create_local_app(root, token=token, sample_benchmark=True)

    (partial,) = root.rglob("manifest.json")
    create_local_app(root, token=token, sample_benchmark=True)
    principal = "local-reader"
    bases = KnowledgeCatalog(root / "catalog.sqlite").list_knowledge_bases(principal)
    sample = next(kb for kb in bases if kb["name"] == "Neutral benchmark")
    scope = AccessScope(principal, sample["workspace_id"], sample["kb_id"])
    registry = BenchmarkRegistry(root / "benchmarks.sqlite")
    (run,) = registry.list(scope)
    assert run["manifest"]["split"] == "development" and run["kind"] == "MEASURED"
    assert partial.read_bytes() == partial_bytes
    (completed,) = (p for p in root.rglob("manifest.json") if p != partial)
    original = {p.name: p.read_bytes() for p in completed.parent.iterdir() if p.is_file()}

    def unexpected_report(*args, **kwargs):
        pytest.fail("reopening a completed sample must not rerun the benchmark")

    monkeypatch.setattr(studio_local, "run_benchmark", unexpected_report)
    create_local_app(root, token=token, sample_benchmark=True)
    assert registry.list(scope) == [run]
    assert {p.name: p.read_bytes() for p in completed.parent.iterdir() if p.is_file()} == original
    assert partial.read_bytes() == partial_bytes
