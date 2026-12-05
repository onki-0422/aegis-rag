import sqlite3

import pytest

from aegisrag import knowledge
from aegisrag.knowledge import AccessScope, KnowledgeCatalog, KnowledgeUnavailable
from aegisrag.retrieval.lexical import Corpus


def _scope(catalog, owner):
    workspace = catalog.create_workspace(owner)
    return AccessScope(owner, workspace, catalog.create_knowledge_base(owner, workspace, "Guides"))


def test_reopen_preserves_versions_sources_and_rollback(tmp_path):
    path = tmp_path / "catalog.sqlite"
    catalog = KnowledgeCatalog(path)
    scope = _scope(catalog, "reader")
    first_source = {"guide.md": "Cafe\u0301 radios use a blue cable.\r\nThe cable clips into the base."}
    first = catalog.publish(scope, first_source)
    second = catalog.publish(scope, {"guide.md": "Café radios use a green cable."})

    reopened = KnowledgeCatalog(path)
    assert reopened.current(scope) == second.version
    assert reopened.get_job(scope, first.job_id) == first
    assert second.version.document_ids == first.version.document_ids
    assert first.version.snapshot == Corpus.build(first_source).snapshot
    assert first.version.snapshot != second.version.snapshot
    assert first.version.id != second.version.id
    assert first.version.hierarchy_fingerprint != second.version.hierarchy_fingerprint
    assert "green" in reopened.search(scope, "Which cable do Café radios use?").hits[0].chunk.text

    reopened.activate(scope, first.version.id)
    result = KnowledgeCatalog(path).search(scope, "Which cable do Café radios use?", source_context=True)
    normalized = "Café radios use a blue cable.\nThe cable clips into the base."
    assert result.version == first.version
    assert result.manifest["hierarchy"] == first.version.hierarchy_fingerprint
    leaf = result.hits[0].chunk
    assert "blue" in leaf.text and leaf.text == normalized[leaf.start:leaf.end]
    assert KnowledgeCatalog(path).get_job(scope, second.job_id) == second


def test_failed_activation_rolls_back_version_documents_and_job(tmp_path):
    path = tmp_path / "catalog.sqlite"
    catalog = KnowledgeCatalog(path)
    scope = _scope(catalog, "reader")
    first = catalog.publish(scope, {"guide.md": "Radios use a blue cable."})
    with sqlite3.connect(path) as connection:
        connection.execute("""
            CREATE TRIGGER fail_activation BEFORE UPDATE OF active_version ON knowledge_bases
            BEGIN SELECT RAISE(ABORT, 'test failed activation'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="failed activation"):
        catalog.publish(scope, {"guide.md": "Radios use a green cable."})
    assert KnowledgeCatalog(path).current(scope) == first.version
    with sqlite3.connect(path) as connection:
        for table in ("versions", "version_documents", "ingestion_jobs"):
            assert connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1


def test_scope_precedes_index_build_and_limits_model_inputs(tmp_path, monkeypatch):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    west = _scope(catalog, "west")
    east = _scope(catalog, "east")
    shared = _scope(catalog, "west")
    catalog.publish(west, {"guide.md": "Radios use a blue cable."})
    foreign = catalog.publish(east, {"guide.md": "Radios use an orange cable."})
    assert catalog.current(west).document_ids != foreign.version.document_ids

    class Encoder:
        dimension, revision, weight_sha256 = 2, "fixture-e5", "fixture-e5-sha"

        def encode_texts(self, texts):
            assert all("orange" not in item for item in texts)
            model_calls.append("encode")
            return [(1.0, 0.0)] * len(texts)

    class Reranker:
        revision, weight_sha256 = "fixture-rerank", "fixture-rerank-sha"

        def score_pairs(self, query, passages):
            assert all("orange" not in item for item in passages)
            model_calls.append("rerank")
            return [1.0] * len(passages)

    model_calls = []
    denied = (
        AccessScope("east", west.workspace_id, west.kb_id),
        AccessScope("west", west.workspace_id, east.kb_id),
        AccessScope("west", shared.workspace_id, west.kb_id),
    )
    with monkeypatch.context() as patch:
        def must_not_build(*args, **kwargs):
            pytest.fail("authorization must precede index construction")

        patch.setattr(knowledge, "EvidenceIndex", must_not_build)
        patch.setattr(knowledge, "SourceHierarchy", must_not_build)
        for scope in denied:
            for options in ({}, {"encoder": Encoder()},
                            {"encoder": Encoder(), "reranker": Reranker()},
                            {"source_context": True}):
                with pytest.raises(KnowledgeUnavailable, match="knowledge base unavailable"):
                    catalog.search(scope, "radio cable", **options)
    assert model_calls == []
    with pytest.raises(KnowledgeUnavailable):
        catalog.activate(west, foreign.version.id)
    with pytest.raises(KnowledgeUnavailable):
        catalog.get_job(west, foreign.job_id)

    result = catalog.search(west, "radio cable", encoder=Encoder(),
                            reranker=Reranker(), source_context=True)
    assert result.hits and all("orange" not in h.chunk.text for h in result.hits)
    assert model_calls == ["encode", "encode", "rerank"]
    assert result.manifest["fingerprint"]
    assert result.manifest["snapshot"] == result.version.snapshot
    assert result.manifest["version_id"] == result.version.id
    assert result.manifest["kb_id"] == west.kb_id


def test_unknown_database_schema_is_rejected(tmp_path):
    path = tmp_path / "future.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version = 4")
    with pytest.raises(ValueError, match="unsupported knowledge catalog schema"):
        KnowledgeCatalog(path)
    empty_claim = tmp_path / "empty-current.sqlite"
    with sqlite3.connect(empty_claim) as connection:
        connection.execute("PRAGMA user_version = 2")
    with pytest.raises(ValueError, match="unsupported knowledge catalog schema"):
        KnowledgeCatalog(empty_claim)
