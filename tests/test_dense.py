from contextlib import closing

import pytest

from aegisrag.adapters.qdrant import DenseIndex
from aegisrag.providers.mock import Embedding, MockProvider, Script, Step, Usage
from aegisrag.retrieval.lexical import Corpus


def embed(text, *values):
    return Step("embed", text, Embedding(values, Usage(1, 0)))


def test_repeated_upsert_and_query():
    corpus = Corpus.build({"a": "red", "b": "blue"})
    docs = (embed("red", 1.0, 0.0), embed("blue", 0.0, 1.0))
    q = embed("color", 0.0, 1.0)
    provider = MockProvider(Script(1, docs + (q,) + docs + (q,)))
    with closing(DenseIndex(corpus, provider, 2)) as index:
        first = index.search("color", 8)
        index.upsert()
        assert first == index.search("color", 8)
        assert [h.chunk.text for h in first] == ["blue", "red"]


def test_dimensions_checked_on_index_and_query():
    corpus = Corpus.build({"a": "red"})
    with pytest.raises(ValueError, match="dimension"):
        DenseIndex(corpus, MockProvider(Script(1, (embed("red", 1.0),))), 2)
    provider = MockProvider(Script(1, (embed("red", 1.0, 0.0), embed("q", 1.0))))
    with (
        closing(DenseIndex(corpus, provider, 2)) as index,
        pytest.raises(ValueError, match="dimension"),
    ):
        index.search("q", 1)


def test_snapshot_isolation_and_stable_tie():
    a = Corpus.build({"a": "red", "b": "blue"})
    b = Corpus.build({"a": "updated"})
    steps = (
        embed("red", 1.0),
        embed("blue", 1.0),
        embed("updated", 1.0),
        embed("q", 1.0),
        embed("q", 1.0),
    )
    encoder = MockProvider(Script(1, steps))
    with (
        closing(DenseIndex(a, encoder, 1)) as first,
        closing(DenseIndex(b, encoder, 1)) as second,
    ):
        assert first.snapshot != second.snapshot
        assert first.search("q", 1)[0].chunk.id == min(c.id for c in a.chunks)
        assert second.search("q", 1)[0].chunk.text == "updated"
