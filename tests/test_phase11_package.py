"""Studio wheel keeps its no-cost fixture and launcher independent of the checkout."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aegisrag import diagnostics
from aegisrag.studio_local import bundled_dataset, create_local_app

ROOT = Path(__file__).resolve().parents[1]


def test_installed_code_fingerprint_uses_only_package_bytes(tmp_path, monkeypatch):
    assert diagnostics.code_fingerprint_kind() == "source_tree"
    source_identity = diagnostics.code_fingerprint()
    monkeypatch.setattr(diagnostics, "ROOT", tmp_path)
    assert diagnostics.code_fingerprint_kind() == "installed_package"
    package_identity = diagnostics.code_fingerprint()
    assert len(package_identity) == 64 and package_identity != source_identity
    assert diagnostics.code_fingerprint() == package_identity


def test_bundled_fixture_bytes_match_frozen_source():
    source = ROOT / "tests/fixtures/phase10/benchmark_v1"
    with bundled_dataset() as packed:
        original = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*")
                    if p.is_file()}
        shipped = {p.relative_to(packed).as_posix(): p.read_bytes() for p in packed.rglob("*")
                   if p.is_file()}
    assert shipped == original


@pytest.mark.loopback_socketpair
def test_package_entry_can_run_sample_and_reopen_without_repo_fixture_path(tmp_path):
    root = tmp_path / "studio"
    token = "package-fixture-token-2026"
    client = TestClient(create_local_app(root, token=token, sample_benchmark=True))
    headers = {"Authorization": f"Bearer {token}"}
    bases = client.get("/v1/studio/catalog", headers=headers).json()["knowledge_bases"]
    benchmark = next(kb for kb in bases if kb["name"] == "Neutral benchmark")
    url = (f"/v1/workspaces/{benchmark['workspace_id']}"
           f"/knowledge-bases/{benchmark['kb_id']}/benchmarks")
    runs = client.get(url, headers=headers).json()["runs"]
    assert len(runs) == 1 and runs[0]["manifest"]["split"] == "development"
    assert runs[0]["kind"] == "MEASURED"
    reopened = TestClient(create_local_app(root, token=token, sample_benchmark=True))
    assert reopened.get(url, headers=headers).json()["runs"] == runs
