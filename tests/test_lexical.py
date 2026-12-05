import json
from pathlib import Path

import pytest

from aegisrag.retrieval.lexical import Corpus, LexicalIndex, read_documents


def test_mixed_han_ascii_identifiers_are_searchable_without_spaces():
    from aegisrag.retrieval.lexical import support_tokens

    assert {"cpu", "usb4", "q7"} <= set(support_tokens("Q7的CPU支持USB4吗"))
    docs = {"device.md": "Q7 的 CPU 使用四核控制器。"}
    assert LexicalIndex(Corpus.build(docs), tokenize=support_tokens).search("这个CPU是什么", 1)


def test_ingest_twice(tmp_path):
    rows = (Path(__file__).parent / "fixtures/corpus.jsonl").read_text().splitlines()
    for raw in rows:
        row = json.loads(raw)
        (tmp_path / row["document"]).write_text(row["text"], encoding="utf-8")
    docs = read_documents(tmp_path)
    a = Corpus.build(docs)
    b = Corpus.build(dict(reversed(docs.items())))
    assert a == b
    hits = LexicalIndex(a).search("REFUNDS?", 2)
    assert hits == LexicalIndex(b).search("REFUNDS?", 2)
    assert [h.chunk.document for h in hits] == ["returns.md"]
    assert not LexicalIndex(a).search("asteroid", 1)


def test_normalized_spans_and_identity():
    corpus = Corpus.build({"x": "e\u0301\r\nabcdef"}, 4, 1)
    assert [(c.start, c.end, c.text) for c in corpus.chunks] == [
        (0, 4, "é\nab"),
        (3, 7, "bcde"),
        (6, 8, "ef"),
    ]
    assert corpus == Corpus.build({"x": "é\nabcdef"}, 4, 1)
    assert corpus.snapshot != Corpus.build({"x": "é\nabcdef"}, 4, 0).snapshot
    assert corpus.chunks[0].id != Corpus.build({"x": "é\nabcdeg"}, 4, 1).chunks[0].id


def test_ties_empty_and_invalid_parameters():
    corpus = Corpus.build({"a": "same", "b": "same"})
    assert [h.chunk.id for h in LexicalIndex(corpus).search("same", 2)] == sorted(
        c.id for c in corpus.chunks
    )
    for docs in ({}, {"x": "..."}):
        assert LexicalIndex(Corpus.build(docs)).search("x", 2) == []
    with pytest.raises(ValueError):
        Corpus.build({}, 2, 2)
    with pytest.raises(ValueError):
        LexicalIndex(corpus).search("x", 0)
