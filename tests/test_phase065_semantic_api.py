"""Optional source translation keeps the API, citation and budget boundaries."""

import json

import pytest
from fastapi.testclient import TestClient

from aegisrag.api import create_app
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.conversation import ConversationService
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.lexical import Corpus, Hit
from aegisrag.semantic import SourceQuoteSelector
from aegisrag.support import SupportChain

DOC = (
    "纸质地图可借阅11天。\n"
    "纸质地图可续借一次。\n"
    "电子地图仅供馆内查看。"
)
TRANSLATIONS = {
    "S1": "The paper map can be borrowed for 11 days.",
    "S2": "The paper map can be renewed once.",
    "S3": "The digital map is only for in-library viewing.",
}


class Completer:
    def __init__(self, output=None, choices=None):
        self.output = output
        self.choices = iter(choices or ["S1"])
        self.calls = 0
        self.prompts = []

    def complete_source_translation(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        if isinstance(self.output, Exception):
            raise self.output
        return json.dumps(TRANSLATIONS) if self.output is None else self.output

    def complete_source_choice(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        return next(self.choices)


class FixedIndex:
    def __init__(self, docs=None):
        self.docs = docs if docs is not None else {"maps.md": DOC}
        corpus = Corpus.build(self.docs)
        self.snapshot = corpus.snapshot
        self.hits = [Hit(chunk, 1.0, "fixture_hybrid") for chunk in corpus.chunks]

    def search(self, _query, k):
        return self.hits[:k]


def _chain(completer, *, docs=None):
    index = FixedIndex(docs)
    generator = GroundedGenerator(SourceQuoteSelector(completer), semantic_selection=True)
    return SupportChain(indexes={"hybrid": index}, generator=generator,
                        strategy="hybrid", k=4), index


def _request(index, question, budget=None):
    return QueryRequest(1, "neutral-semantic", question, "conventional", index.snapshot,
                        "fixture", budget or Budget(3, 1, 2))


def test_semantic_generator_has_one_call_and_typed_error_and_budget_paths():
    complete = Completer()
    chain, index = _chain(complete)
    question = "How many days can I borrow the paper map?"
    answer = chain.invoke(_request(index, question))
    assert (answer.result.status, answer.result.reason) == ("answered", "verified_semantic_quote")
    assert (answer.retrieval_passes, answer.generations, complete.calls) == (1, 2, 2)
    assert answer.sources[0].claim == DOC[answer.sources[0].start:answer.sources[0].end]
    assert answer.sources[0].claim == "纸质地图可借阅11天。"
    assert question not in complete.prompts[0]

    exhausted = chain.invoke(_request(index, question, Budget(2, 1, 1)))
    assert (exhausted.result.status, exhausted.result.reason) == ("abstained", "generation_budget")
    assert (exhausted.retrieval_passes, exhausted.generations, complete.calls) == (1, 0, 2)

    empty, empty_index = _chain(Completer(), docs={})
    no_evidence = empty.invoke(_request(empty_index, question))
    assert (no_evidence.result.status, no_evidence.result.reason) == ("abstained", "no_evidence")
    assert (no_evidence.retrieval_passes, no_evidence.generations) == (1, 0)

    timeout, timeout_index = _chain(Completer(TimeoutError("local timeout")))
    timed = timeout.invoke(_request(timeout_index, question))
    assert (timed.result.status, timed.result.reason) == ("error", "provider_timeout")
    assert (timed.retrieval_passes, timed.generations) == (1, 1)

    failed, failed_index = _chain(Completer(OSError("local process failed")))
    broken = failed.invoke(_request(failed_index, question))
    assert (broken.result.status, broken.result.reason) == ("error", "local_model_failed")
    assert (broken.retrieval_passes, broken.generations) == (1, 1)


def test_same_session_explicit_identifier_correction_uses_current_object():
    docs = {"probes.md": "K4探针每隔12个月校准一次。\nK5探针每隔6个月校准一次。"}
    translations = json.dumps({
        "S1": "The K4 probe is calibrated every 12 months.",
        "S2": "The K5 probe is calibrated every 6 months.",
    })
    complete = Completer(translations, ["S1", "S2"])
    chain, _ = _chain(complete, docs=docs)
    service = ConversationService(chain)
    first = service.turn("caller-a", "How often is the K4 probe calibrated?")
    assert first.response.result.status == "answered"
    assert first.response.sources[0].claim == "K4探针每隔12个月校准一次。"

    corrected = service.turn("caller-a", "No, I meant the K5 probe. How often is it calibrated?")
    assert "K5" in corrected.resolved_query
    assert corrected.response.result.status == "answered"
    assert corrected.response.sources[0].claim == "K5探针每隔6个月校准一次。"
    assert corrected.response.sources[0].claim == docs["probes.md"][
        corrected.response.sources[0].start:corrected.response.sources[0].end
    ]
    assert (corrected.response.retrieval_passes, corrected.response.generations,
            complete.calls) == (1, 2, 4)


@pytest.mark.loopback_socketpair
def test_semantic_api_preserves_followup_correction_and_caller_isolation():
    complete = Completer(choices=["S1", "S2", "NONE"])
    chain, index = _chain(complete)
    client = TestClient(create_app(ConversationService(chain), access_token="neutral-secret"))
    headers = {"Authorization": "Bearer neutral-secret"}
    assert client.get("/health/ready").status_code == 401

    def turn(session, question, budget=None):
        body = {"schema_version": 1, "session_id": session, "question": question}
        if budget is not None:
            body["budget"] = budget
        result = client.post("/v1/chat/turn", headers=headers, json=body)
        assert result.status_code == 200
        return result.json()

    first = turn("caller-a", "How many days can I borrow the paper map?")
    assert first["status"] == "answered" and first["reason"] == "verified_semantic_quote"
    assert (first["retrieval_passes"], first["generations"]) == (1, 2)
    assert first["snapshot"] == index.snapshot
    quote = first["sources"][0]
    assert quote["claim"] == DOC[quote["start"]:quote["end"]]
    assert quote["claim"] == "纸质地图可借阅11天。"
    assert complete.calls == 2

    isolated = turn("caller-b", "Can I renew it?")
    assert (isolated["status"], isolated["reason"]) == ("abstained", "missing_context")
    assert (isolated["retrieval_passes"], isolated["generations"], complete.calls) == (0, 0, 2)

    followed = turn("caller-a", "Can I renew it?")
    assert "paper map" in followed["resolved_query"]
    assert followed["status"] == "answered"
    assert followed["sources"][0]["claim"] == "纸质地图可续借一次。"
    assert (followed["retrieval_passes"], followed["generations"], complete.calls) == (1, 2, 4)

    corrected = turn("caller-a", "Another question: How many days can I borrow the digital map?")
    assert corrected["status"] == "abstained" and not corrected["sources"]
    assert (corrected["retrieval_passes"], corrected["generations"]) == (1, 2)

    budget = turn("caller-a", "How many days can I borrow the paper map?",
                  {"steps": 2, "retrievals": 1, "generations": 0})
    assert (budget["status"], budget["reason"]) == ("abstained", "generation_budget")
    assert budget["generations"] == 0

    reset = client.post("/v1/chat/reset", headers=headers,
                        json={"schema_version": 1, "session_id": "caller-a"})
    assert reset.status_code == 200 and reset.json()["reset"]
    assert turn("caller-a", "Can I renew it?")["reason"] == "missing_context"
