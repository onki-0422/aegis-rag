import sqlite3

import pytest
from fastapi.testclient import TestClient

from aegisrag.knowledge import AccessScope, KnowledgeCatalog, KnowledgeUnavailable
from aegisrag.studio_api import create_catalog_app


def _setup(tmp_path):
    path = tmp_path / "catalog.sqlite"
    catalog = KnowledgeCatalog(path)
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guides")
    return path, catalog, AccessScope("reader", workspace, kb)


def test_replace_delete_and_restart_use_complete_active_versions(tmp_path):
    path, catalog, scope = _setup(tmp_path)
    first = catalog.ingest_upload(scope, "guide.md", b"# Cables\nLantern uses a blue cable.", "upload")
    companion = catalog.ingest_upload(scope, "other.txt", b"Beacon uses a white cable.", "other")
    old_version = catalog.current(scope)
    changed = catalog.replace_document(scope, first.document_id,
                                       b"# Cables\nLantern uses a green cable.", "replace")
    assert changed.status == "ready" and changed.document_id == first.document_id
    assert changed.version_id != old_version.id
    assert KnowledgeCatalog(path).replace_document(scope, first.document_id,
                                                    b"# Cables\nLantern uses a green cable.", "replace") == changed
    assert "green" in catalog.inspect_document(scope, first.document_id)["source"]
    result = KnowledgeCatalog(path).search(scope, "Lantern cable", source_context=True)
    assert result.version.id == changed.version_id
    assert result.hits and all("blue" not in hit.chunk.text for hit in result.hits)
    assert result.manifest["version_id"] == changed.version_id

    class Encoder:
        dimension, revision, weight_sha256 = 2, "fixture", "fixture-sha"

        def encode_texts(self, texts):
            assert all("blue" not in text for text in texts)
            return [(1.0, 0.0)] * len(texts)

    class Reranker:
        revision, weight_sha256 = "fixture", "fixture-sha"

        def score_pairs(self, query, passages):
            assert all("blue" not in text for text in passages)
            return [1.0] * len(passages)

    catalog.search(scope, "Lantern cable", encoder=Encoder(),
                   reranker=Reranker(), source_context=True)
    removed = catalog.delete_document(scope, first.document_id, "delete")
    assert removed.status == "ready" and removed.version_id != changed.version_id
    assert KnowledgeCatalog(path).delete_document(scope, first.document_id, "delete") == removed
    with pytest.raises(KnowledgeUnavailable):
        catalog.inspect_document(scope, first.document_id)
    result = KnowledgeCatalog(path).search(scope, "Lantern cable", source_context=True)
    assert all(hit.chunk.document != "guide.md" for hit in result.hits)
    catalog.delete_document(scope, companion.document_id, "last")
    empty = KnowledgeCatalog(path).search(scope, "Beacon cable", source_context=True)
    assert empty.hits == () and empty.version.document_ids == {}


def test_failed_mutation_does_not_change_active_version(tmp_path):
    path, catalog, scope = _setup(tmp_path)
    original = catalog.ingest_upload(scope, "guide.md", b"Lantern uses a blue cable.", "upload")
    before = catalog.current(scope)
    failed = catalog.replace_document(scope, original.document_id, b"private\xff", "invalid")
    assert failed.status == "failed" and failed.error == "invalid_utf8"
    assert catalog.current(scope) == before
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TRIGGER fail_mutation BEFORE UPDATE OF active_version
                       ON knowledge_bases BEGIN SELECT RAISE(ABORT, 'interrupted'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
        catalog.replace_document(scope, original.document_id, b"Lantern uses a green cable.", "retry")
    reopened = KnowledgeCatalog(path)
    assert reopened.current(scope) == before
    assert "blue" in reopened.search(scope, "Lantern cable").hits[0].chunk.text
    with pytest.raises(KnowledgeUnavailable):
        reopened.get_upload_job(scope.principal, scope.workspace_id, scope.kb_id, "retry")
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_search_pins_version_before_concurrent_replacement(tmp_path, monkeypatch):
    path, catalog, scope = _setup(tmp_path)
    first = catalog.ingest_upload(scope, "guide.md", b"Lantern uses a blue cable.", "upload")
    old_id = catalog.current(scope).id
    restore = KnowledgeCatalog._restore_sources
    changed = []

    def replace_after_read(version, documents):
        if not changed:
            changed.append(KnowledgeCatalog(path).replace_document(
                scope, first.document_id, b"Lantern uses a green cable.", "concurrent"))
        return restore(version, documents)

    with monkeypatch.context() as patch:
        patch.setattr(KnowledgeCatalog, "_restore_sources", staticmethod(replace_after_read))
        in_flight = catalog.search(scope, "Lantern cable", source_context=True)
    assert in_flight.version.id == old_id
    assert in_flight.manifest["version_id"] == old_id
    assert "blue" in in_flight.hits[0].chunk.text
    after = KnowledgeCatalog(path).search(scope, "Lantern cable", source_context=True)
    assert after.version.id == changed[0].version_id
    assert "green" in after.hits[0].chunk.text


@pytest.mark.loopback_socketpair
def test_http_mutations_are_scoped_and_idempotent(tmp_path):
    path, catalog, scope = _setup(tmp_path)
    catalog.create_workspace("other")
    client = TestClient(create_catalog_app(catalog, {"read-token": "reader", "other-token": "other"}))
    root = f"/v1/workspaces/{scope.workspace_id}/knowledge-bases/{scope.kb_id}"
    own = {"Authorization": "Bearer read-token"}
    other = {"Authorization": "Bearer other-token"}
    first = client.post(f"{root}/documents", headers=own,
                        params={"name": "guide.md", "request_id": "upload"},
                        content=b"Lantern uses a blue cable.").json()
    url = f"{root}/documents/{first['document_id']}"
    assert client.put(url, headers=other, params={"request_id": "foreign"},
                      content=b"secret").status_code == 404
    changed = client.put(url, headers=own, params={"request_id": "replace"},
                         content=b"Lantern uses a green cable.")
    assert changed.status_code == 200 and changed.json()["status"] == "ready"
    assert client.put(url, headers=own, params={"request_id": "replace"},
                      content=b"Lantern uses a green cable.").json() == changed.json()
    assert client.put(url, headers=own, params={"request_id": "replace"},
                      content=b"different").status_code == 409
    assert "green" in client.get(url, headers=own).json()["source"]
    deleted = client.delete(url, headers=own, params={"request_id": "delete"})
    assert deleted.status_code == 200 and deleted.json()["status"] == "ready"
    assert client.delete(url, headers=own, params={"request_id": "delete"}).json() == deleted.json()
    assert client.get(url, headers=own).status_code == 404
    assert KnowledgeCatalog(path).search(scope, "Lantern cable").hits == ()


def test_schema_two_migration_keeps_ready_and_failed_jobs(tmp_path):
    path, catalog, scope = _setup(tmp_path)
    ready = catalog.ingest_upload(scope, "guide.md", b"Lantern uses a blue cable.", "ready")
    failed = catalog.ingest_upload(scope, "bad.md", b"invalid\xff", "failed")
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE upload_jobs DROP COLUMN operation")
        db.execute("PRAGMA user_version = 2")
    migrated = KnowledgeCatalog(path)
    assert migrated.get_upload_job(scope.principal, scope.workspace_id, scope.kb_id, "ready") == ready
    assert migrated.get_upload_job(scope.principal, scope.workspace_id, scope.kb_id, "failed") == failed
    assert migrated.replace_document(scope, ready.document_id, b"Lantern uses green.", "new").status == "ready"
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
