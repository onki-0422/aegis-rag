import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aegisrag.adapters.langchain import LangChainGenerator
from aegisrag.baseline import ExtractiveGenerator, run
from aegisrag.cli import main
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.retrieval.lexical import Corpus, Hit, LexicalIndex

CORPUS = Corpus.build({"a": "refund policy", "b": "delivery policy"})
REQUEST = QueryRequest(
    1, "q", "refund", "conventional", CORPUS.snapshot, "test", Budget(2, 1, 1)
)


class OrderedIndex:
    snapshot = CORPUS.snapshot

    def __init__(self, method, chunks):
        self.hits = [Hit(c, 1 / rank, method) for rank, c in enumerate(chunks, 1)]
        self.calls = 0

    def search(self, query, k):
        self.calls += 1
        return self.hits[:k]


@pytest.mark.parametrize("strategy", ["lexical", "dense", "fused"])
def test_routes_and_ties(strategy):
    a = OrderedIndex("lexical", CORPUS.chunks)
    b = OrderedIndex("dense", reversed(CORPUS.chunks))
    indexes = {"lexical": a, "dense": b}
    report = run(
        REQUEST, indexes=indexes, generator=ExtractiveGenerator(), strategy=strategy
    )
    assert (a.calls, b.calls) == (int(strategy != "dense"), int(strategy != "lexical"))
    assert report.generations == report.retrieval_passes == 1
    expected = (
        sorted(CORPUS.chunks, key=lambda c: c.id)
        if strategy == "fused"
        else [h.chunk for h in indexes[strategy].hits]
    )
    assert [h.chunk for h in report.hits] == list(expected)
    assert report.result.citations[0].chunk_id == report.hits[0].chunk.id


def test_langchain_boundary_and_bad_citation():
    calls = []

    def chat(messages):
        payload = json.loads(messages[1].content)
        assert payload["query"] == "refund"
        (doc,) = payload["evidence"]
        calls.append(doc)
        return AIMessage(
            content=json.dumps(
                {
                    "schema_version": 1,
                    "status": "answered",
                    "answer": "refund policy",
                    "reason": "supported",
                    "citations": [
                        {
                            "claim": "refund policy",
                            "chunk_id": doc["chunk_id"]
                            if len(calls) == 1
                            else "invalid",
                            "start": doc["start"],
                            "end": doc["end"],
                        }
                    ],
                }
            )
        )

    generator = LangChainGenerator(RunnableLambda(chat))
    kwargs = {"indexes": {"lexical": LexicalIndex(CORPUS)}, "generator": generator}
    assert run(REQUEST, **kwargs).result.status == "answered"
    assert run(REQUEST, **kwargs).result.status == "error"
    assert len(calls) == 2 and calls[0]["text"] == "refund policy"


@pytest.mark.parametrize(
    "query,budget,passes",
    [
        ("absent", Budget(2, 1, 1), 1),
        ("refund", Budget(1, 1, 1), 1),
        ("refund", Budget(2, 0, 1), 0),
        ("refund", Budget(2, 1, 0), 1),
    ],
)
def test_abstain_without_generation(query, budget, passes):
    class Never:
        def answer(self, query, hits):
            pytest.fail("unexpected generation")

    report = run(
        replace(REQUEST, query=query, budget=budget),
        indexes={"lexical": LexicalIndex(CORPUS)},
        generator=Never(),
    )
    assert report.result.status == "abstained"
    assert (report.retrieval_passes, report.generations) == (passes, 0)


def test_wrong_snapshot_rejected():
    with pytest.raises(ValueError, match="snapshot"):
        run(
            replace(REQUEST, corpus_snapshot="stale"),
            indexes={"lexical": LexicalIndex(CORPUS)},
            generator=ExtractiveGenerator(),
        )


def test_cli_round_trip_and_tamper(tmp_path, capsys):
    (tmp_path / "policy.md").write_text("Refunds within 30 days.")
    path = tmp_path / "index.json"
    main(["ingest", str(tmp_path), str(path)])
    snapshot = json.loads(capsys.readouterr().out)["snapshot"]
    main(["query", str(path), "refunds"])
    output = json.loads(capsys.readouterr().out)
    assert output["snapshot"] == snapshot
    chunk = output["hits"][0]["chunk"]
    citation = output["result"]["citations"][0]
    assert chunk["document"] == "policy.md" and chunk["id"] == citation["chunk_id"]
    assert (
        "Refunds within 30 days."[citation["start"] : citation["end"]]
        == output["result"]["answer"]
    )
    main(["query", str(path), "alien"])
    assert json.loads(capsys.readouterr().out)["result"]["status"] == "abstained"
    data = json.loads(path.read_text())
    data["documents"]["policy.md"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        main(["query", str(path), "refunds"])
