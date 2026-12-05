import sqlite3

import pytest
from fastapi.testclient import TestClient

from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.studio_api import create_catalog_app


@pytest.mark.loopback_socketpair
def test_ten_uploads_retry_and_exact_inspection(tmp_path):
    path = tmp_path / "catalog.sqlite"
    catalog = KnowledgeCatalog(path)
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guides")
    client = TestClient(create_catalog_app(catalog, {"reader-token": "reader"}))
    root = f"/v1/workspaces/{workspace}/knowledge-bases/{kb}"
    headers = {"Authorization": "Bearer reader-token"}
    for number in range(10):
        content = f"# Section {number}\r\nCafé lamp {number} uses a blue cable.".encode()
        response = client.post(f"{root}/documents", headers=headers,
                               params={"name": f"guide-{number}.md", "request_id": f"r-{number}"},
                               content=content)
        assert response.status_code == 200, response.text
        job = response.json()
        assert job["status"] == "ready" and job["document_count"] == number + 1
        assert job["chunk_count"] == number + 1
        assert client.post(f"{root}/documents", headers=headers,
                           params={"name": f"guide-{number}.md", "request_id": f"r-{number}"},
                           content=content).json() == job
        assert client.get(f"{root}/jobs/{job['id']}", headers=headers).json() == job
        inspected = client.get(f"{root}/documents/{job['document_id']}", headers=headers).json()
        assert inspected["source"] == content.decode().replace("\r\n", "\n")
        assert any(f"Section {number}" in chunk["context"] for chunk in inspected["chunks"])
        for chunk in inspected["chunks"]:
            assert inspected["source"][chunk["start"]:chunk["end"]] == chunk["text"]
    assert KnowledgeCatalog(path).get_upload_job(  # survives process-local object replacement
        "reader", workspace, kb, "r-0"
    ).status == "ready"
    duplicate = client.post(f"{root}/documents", headers=headers,
                            params={"name": "guide-0.md", "request_id": "another-request"},
                            content=b"# Changed\nA red cable.").json()
    assert duplicate["status"] == "failed" and duplicate["error"] == "document_exists"
    original_id = KnowledgeCatalog(path).current(AccessScope("reader", workspace, kb)).document_ids["guide-0.md"]
    assert client.get(f"{root}/documents/{original_id}", headers=headers).json()["source"].startswith("# Section 0")
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


@pytest.mark.loopback_socketpair
def test_failures_and_scope_do_not_expose_upload(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    west = catalog.create_workspace("west")
    catalog.create_workspace("east")
    kb = catalog.create_knowledge_base("west", west, "Guides")
    client = TestClient(create_catalog_app(catalog, {"west-token": "west", "east-token": "east"}))
    root = f"/v1/workspaces/{west}/knowledge-bases/{kb}"
    west_header = {"Authorization": "Bearer west-token"}
    east_header = {"Authorization": "Bearer east-token"}
    secret = b"secret-value-should-not-appear\xff"
    failed = client.post(f"{root}/documents", headers=west_header,
                         params={"name": "guide.md", "request_id": "broken"}, content=secret)
    assert failed.status_code == 200 and failed.json()["status"] == "failed"
    assert failed.json()["error"] == "invalid_utf8"
    assert "secret-value" not in failed.text
    assert client.post(f"{root}/documents", headers=west_header,
                       params={"name": "guide.md", "request_id": "broken"},
                       content=secret).json() == failed.json()
    assert client.get(f"{root}/jobs/{failed.json()['id']}", headers=east_header).status_code == 404
    assert client.post(f"{root}/documents", headers=west_header,
                       params={"name": "guide.md", "request_id": "broken"},
                       content=b"different").status_code == 409
    oversized = client.post(f"{root}/documents", headers=west_header,
                            params={"name": "guide.txt", "request_id": "large"},
                            content=b"A" * (256 * 1024 + 1))
    assert oversized.status_code == 200 and oversized.json()["error"] == "too_large"
    bad_name = client.post(f"{root}/documents", headers=west_header,
                           params={"name": "../secret.md", "request_id": "path"},
                           content=b"ordinary text")
    assert bad_name.json()["status"] == "failed" and bad_name.json()["error"] == "invalid_name"
    assert client.post(f"{root}/documents", headers=west_header,
                       params={"name": "guide.pdf", "request_id": "format"},
                       content=b"ordinary text").json()["error"] == "invalid_name"
    assert client.post(f"{root}/documents", headers=east_header,
                       params={"name": "guide.md", "request_id": "foreign"},
                       content=b"hello").status_code == 404
    ready = client.post(f"{root}/documents", headers=west_header,
                        params={"name": "good.md", "request_id": "good"},
                        content=b"# Neutral\nA blue cable.").json()
    assert client.get(f"{root}/documents/{ready['document_id']}",
                      headers=east_header).status_code == 404
    assert client.get(f"{root}/jobs/{ready['id']}").status_code == 401


def test_schema_one_migration_preserves_published_sources(tmp_path):
    path = tmp_path / "catalog.sqlite"
    original = KnowledgeCatalog(path)
    workspace = original.create_workspace("reader")
    kb = original.create_knowledge_base("reader", workspace, "Guides")
    scope = AccessScope("reader", workspace, kb)
    first = original.publish(scope, {"old.md": "# Old\nA blue cable."})
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE upload_jobs")
        db.execute("PRAGMA user_version = 1")
    migrated = KnowledgeCatalog(path)
    assert migrated.current(scope) == first.version
    assert migrated.get_job(scope, first.job_id) == first
    job = migrated.ingest_upload(scope, "new.txt", b"A green cable.", "new")
    assert job.status == "ready" and job.document_count == 2
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
