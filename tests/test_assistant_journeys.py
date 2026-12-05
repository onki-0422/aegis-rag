import json

import pytest
from fastapi.testclient import TestClient

from aegisrag import studio_local
from aegisrag.assistant import AssistantRuntime, TurnPlan
from aegisrag.contracts import Budget
from aegisrag.retrieval.lexical import Chunk, Hit
from aegisrag.synthesis import CitedSynthesis


def prompt_data(prompt):
    return json.loads(prompt.user)


class ScriptedChat:
    def __init__(self):
        self.plans = []
        self.drafts = []

    def complete_turn_plan(self, prompt):
        data = prompt_data(prompt)
        self.plans.append(data)
        return json.dumps({"action": "answer", "queries": [data["current_question"]],
                           "clarification": ""})

    def complete_cited_reply(self, prompt):
        data = prompt_data(prompt)
        self.drafts.append(data)
        return json.dumps({"answer": data["passages"][0]["text"], "sources": [1]})

    def complete_support_verdict(self, prompt):
        return "SUPPORTED"


@pytest.mark.loopback_socketpair
def test_studio_carries_grounded_conversation_only_in_same_scope_and_version(tmp_path, monkeypatch):
    model = ScriptedChat()
    monkeypatch.setattr(studio_local, "LocalChat", lambda *args: model)
    token = "synthetic-conversation-fixture"
    client = TestClient(studio_local.create_local_app(tmp_path, token=token, model=tmp_path,
                                                      executable=tmp_path, device="fixture"))
    client.headers["Authorization"] = "Bearer " + token
    bases = client.get("/v1/studio/catalog").json()["knowledge_bases"]
    roots = [f"/v1/workspaces/{b['workspace_id']}/knowledge-bases/{b['kb_id']}" for b in bases]
    for root in roots[:2]:
        r = client.post(root + "/documents?name=museum.txt&request_id=first",
                        content=b"Evening visits begin at the west gate.")
        assert r.json()["status"] == "ready"

    def ask(root, session, question):
        result = client.post(root + "/workflow/turn", json={"schema_version": 1,
                             "session_id": session, "question": question})
        assert result.json()["status"] == "answered", result.text

    ask(roots[0], "s", "Where do evening visits begin?")
    ask(roots[0], "s", "Say that more simply.")
    assert model.plans[-1]["history"][-1]["question"] == "Where do evening visits begin?"
    assert "reply" not in model.plans[-1]["history"][-1]
    assert "west gate" in model.drafts[-1]["history"][-1]["reply"]
    ask(roots[1], "s", "Where do evening visits begin?")
    assert model.plans[-1]["history"] == []

    ask(roots[0], "other", "Where do evening visits begin?")
    assert model.plans[-1]["history"] == []
    client.post(roots[0] + "/documents?name=extra.txt&request_id=next", content=b"Lunch is at noon.")
    ask(roots[0], "s", "Where do evening visits begin?")
    assert model.plans[-1]["history"] == []
    reset = client.post(roots[0] + "/workflow/reset", json={"schema_version": 1, "session_id": "s"})
    assert reset.json()["reset"] is True
    ask(roots[0], "s", "Where do evening visits begin?")
    assert model.plans[-1]["history"] == []


def test_comparison_search_is_bounded_and_interleaves_both_options():
    class Planner(ScriptedChat):
        def complete_turn_plan(self, prompt):
            return json.dumps({"action": "compare", "queries": ["room A", "room B"],
                               "clarification": ""})

    class SearchIndex:
        snapshot = "v1"

        def __init__(self):
            self.queries = []

        def search(self, query, k):
            self.queries.append(query)
            return [Hit(Chunk(query + str(i), query, "v1", 0, 5, "words"), 1.0, "lexical")
                    for i in range(4)]

    model, index = Planner(), SearchIndex()
    runtime = AssistantRuntime(CitedSynthesis(model))
    result = runtime.turn(("session",), "compare them", index)
    assert index.queries == ["room A", "room B"]
    assert [h.chunk.document for h in result.evidence] == ["room A", "room B", "room A", "room B"]
    assert result.generations == 3 and result.retrieval_passes == 2
    result = runtime.turn(("limited",), "compare them", index, Budget(0, 0, 0))
    assert result.generations == 0 and result.retrieval_passes == 0


def test_clarification_and_explanation_preserve_history_without_unsupported_facts():
    class Planner(ScriptedChat):
        action = "clarify"

        def complete_turn_plan(self, prompt):
            return json.dumps({"action": self.action, "queries": [],
                               "clarification": "Which room?" if self.action == "clarify" else ""})

    class Index:
        snapshot = "v1"
        chunks = (Chunk("a", "room", "v1", 0, 17, "The room is blue."),)

        def search(self, query, k):
            pytest.fail("small collections and prior-source explanations need no search")

    model = Planner()
    runtime = AssistantRuntime(CitedSynthesis(model))
    class EmptyIndex:
        snapshot = "v1"

        def search(self, query, k):
            return []

    first = runtime.turn(("session",), "where?", EmptyIndex())
    assert first.message == "Which room?" and not first.sources and first.generations == 2
    model.action = "answer"
    second = runtime.turn(("session",), "the room", Index())
    assert second.result.status == "answered"
    model.action = "explain"
    third = runtime.turn(("session",), "simpler", Index())
    assert third.result.status == "answered" and third.retrieval_passes == 0
    runtime.reset(("session",))
    runtime.turn(("session",), "blue?", Index())
    assert model.drafts[-1]["history"] == []


def test_rejected_clarification_answers_from_documents_within_budget():
    class Planner(ScriptedChat):
        def complete_turn_plan(self, prompt):
            return json.dumps({"action": "clarify", "queries": [], "clarification": "Where is it?"})

        def complete_support_verdict(self, prompt):
            return "UNSUPPORTED" if "proposed_clarification" in prompt.user else "SUPPORTED"

    class Index:
        snapshot = "v1"
        chunks = (Chunk("a", "room", "v1", 0, 17, "The room is blue."),)

    runtime = AssistantRuntime(CitedSynthesis(Planner()))
    reply = runtime.turn(("session",), "Where is the room?", Index())
    assert reply.result.status == "answered" and reply.generations == 3
    limited = runtime.turn(("other",), "Where is the room?", Index(), Budget(4, 1, 3))
    assert limited.result.status == "answered" and limited.generations == 3


def test_empty_clarification_uses_evidence_path_without_inventing_a_question():
    plan = TurnPlan.parse('{"action":"clarify","queries":[],"clarification":""}', "When?")
    assert plan.action == "answer" and plan.queries == ("When?",)
    searchable = TurnPlan.parse(
        '{"action":"clarify","queries":["red box outdoor use"],"clarification":"Do you mean red?"}',
        "Can the red one go outside?")
    assert searchable.action == "answer" and searchable.queries == ("red box outdoor use",)
