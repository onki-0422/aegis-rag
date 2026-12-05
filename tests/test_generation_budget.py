"""Logical budgets and reported calls for optional multi-generation answers."""

from aegisrag.baseline import run
from aegisrag.contracts import AnswerResult, Budget, Citation, QueryRequest
from aegisrag.conversation import ConversationService
from aegisrag.execution import instrument
from aegisrag.retrieval.lexical import Corpus, Hit
from aegisrag.support import SupportChain


class TwoCallGenerator:
    required_generations = 2

    def __init__(self, *, failure=False):
        self.calls = 0
        self.last_generations = 0
        self.failure = failure

    def answer(self, _query, hits):
        self.last_generations = 0
        self.calls += 1
        self.last_generations += 1
        if self.failure:
            raise TimeoutError("second local call timed out")
        self.calls += 1
        self.last_generations += 1
        chunk = hits[0].chunk
        return AnswerResult(1, "answered", chunk.text,
                            (Citation(chunk.text, chunk.id, chunk.start, chunk.end),),
                            "two_call_fixture")


class OldGenerator:
    def __init__(self, *, failure=False):
        self.calls = 0
        self.failure = failure

    def answer(self, _query, hits):
        self.calls += 1
        if self.failure:
            raise TimeoutError("old local call timed out")
        chunk = hits[0].chunk
        return AnswerResult(1, "answered", chunk.text,
                            (Citation(chunk.text, chunk.id, chunk.start, chunk.end),),
                            "one_call_fixture")


class FixedIndex:
    def __init__(self):
        corpus = Corpus.build({"guide.md": "地图册可借阅14天。"})
        self.snapshot = corpus.snapshot
        self.hits = [Hit(chunk, 1.0, "fixture") for chunk in corpus.chunks]

    def search(self, _query, k):
        return self.hits[:k]


def _index():
    return FixedIndex()


def _request(index, budget):
    return QueryRequest(1, "budget-fixture", "地图册借阅多久？", "conventional",
                        index.snapshot, "fixture", budget)


def test_two_generation_budget_blocks_before_any_model_call():
    index = _index()
    generator = TwoCallGenerator()
    for budget in (Budget(2, 1, 2), Budget(3, 1, 1)):
        report = run(_request(index, budget), indexes={"lexical": index},
                     generator=generator)
        assert (report.result.status, report.result.reason) == (
            "abstained", "generation_budget"
        )
        assert (report.retrieval_passes, report.generations, generator.calls) == (1, 0, 0)


def test_two_generation_result_reports_both_calls_and_partial_timeout():
    index = _index()
    complete = TwoCallGenerator()
    result = run(_request(index, Budget(3, 1, 2)), indexes={"lexical": index},
                 generator=complete)
    assert result.result.status == "answered"
    assert (result.retrieval_passes, result.generations, complete.calls) == (1, 2, 2)

    partial = TwoCallGenerator(failure=True)
    failure = run(_request(index, Budget(3, 1, 2)), indexes={"lexical": index},
                  generator=partial)
    assert (failure.result.status, failure.result.reason) == ("error", "provider_timeout")
    assert (failure.retrieval_passes, failure.generations, partial.calls) == (1, 1, 1)


def test_conversation_uses_generator_requirement_as_default_budget():
    index = _index()
    multi = TwoCallGenerator()
    service = ConversationService(SupportChain(indexes={"lexical": index}, generator=multi))
    turn = service.turn("caller-a", "地图册借阅多久？")
    assert turn.response.result.status == "answered"
    assert (turn.response.retrieval_passes, turn.response.generations, multi.calls) == (1, 2, 2)

    instrument(service)
    observed = service.turn("caller-b", "地图册借阅多久？")
    assert observed.response.result.status == "answered"
    assert (observed.response.retrieval_passes, observed.response.generations, multi.calls) == (
        1, 2, 4
    )


def test_legacy_generators_keep_one_generation_and_timeout_count():
    index = _index()
    legacy = OldGenerator()
    report = run(_request(index, Budget(2, 1, 1)), indexes={"lexical": index},
                 generator=legacy)
    assert report.result.status == "answered"
    assert (report.retrieval_passes, report.generations, legacy.calls) == (1, 1, 1)

    failed = OldGenerator(failure=True)
    report = run(_request(index, Budget(2, 1, 1)), indexes={"lexical": index},
                 generator=failed)
    assert (report.result.status, report.result.reason) == ("error", "provider_timeout")
    assert (report.retrieval_passes, report.generations, failed.calls) == (1, 1, 1)
