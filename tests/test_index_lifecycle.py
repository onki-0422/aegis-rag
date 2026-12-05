import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from aegisrag.index_cache import IndexCache
from aegisrag.knowledge import AccessScope, KnowledgeCatalog, KnowledgeUnavailable
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus


def test_catalog_reuses_index_and_rebuilds_on_source_or_model_change(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Workshop")
    scope = AccessScope("reader", workspace, kb)
    first = catalog.publish(scope, {"guide.txt": "Guests register at the river desk."})

    class Encoder:
        revision, weight_sha256, dimension = "fixture-v1", "fixture-sha", 2

        def __init__(self):
            self.encodings = 0

        def encode_texts(self, texts):
            self.encodings += 1
            return [(1.0, 0.0)] * len(texts)

    encoder = Encoder()
    old_version, old_index, manifest = catalog.open_index(scope, encoder=encoder)
    with ThreadPoolExecutor(max_workers=3) as pool:
        opened = list(pool.map(lambda _: catalog.open_index(scope, encoder=encoder), range(3)))
    assert all(item[1] is old_index for item in opened) and encoder.encodings == 1
    manifest["strategy"] = "mutated by caller"
    assert catalog.open_index(scope, encoder=encoder)[2]["strategy"] == "hybrid"
    with pytest.raises(KnowledgeUnavailable):
        catalog.open_index(AccessScope("foreign", workspace, kb), encoder=encoder)
    assert encoder.encodings == 1
    encoder.revision = "fixture-v2"
    assert catalog.open_index(scope, encoder=encoder)[1] is not old_index
    catalog.publish(scope, {"guide.txt": "Guests register at the hill desk."})
    new_version, new_index, _ = catalog.open_index(scope, encoder=encoder)
    assert new_version.id != old_version.id and "river" in old_index.chunks[0].text
    assert "hill" in new_index.chunks[0].text
    with sqlite3.connect(catalog.path) as db:
        db.execute("UPDATE version_documents SET source=? WHERE version_id=?",
                   ("tampered text", new_version.id))
    with pytest.raises(ValueError, match="identity mismatch"):
        catalog.open_index(scope, encoder=encoder)
    assert first.version.id == old_version.id


def test_index_cache_bounds_entries_and_rebuilds_evicted_indexes():
    cache = IndexCache(capacity=1)
    docs = {"guide.txt": "Guests register at the river desk."}
    calls = []

    def build():
        calls.append("build")
        return EvidenceIndex(Corpus.build(docs), docs), {"snapshot": "fixture"}

    first = cache.get(("a",), build)[0]
    assert cache.get(("a",), build)[0] is first
    cache.get(("b",), build)
    assert cache.get(("a",), build)[0] is not first
    assert len(calls) == 3
    over_budget = IndexCache(max_characters=1)
    assert over_budget.get(("a",), build)[0] is not over_budget.get(("a",), build)[0]
