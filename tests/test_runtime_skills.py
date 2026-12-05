import json

import pytest

from aegisrag.assistant import AssistantRuntime
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.skills import SKILLS, Skill
from aegisrag.synthesis import CitedSynthesis


class SelectingModel:
    def __init__(self, action):
        self.action = action
        self.plan_data = None
        self.draft = None

    def complete_turn_plan(self, prompt):
        self.plan_data = json.loads(prompt.user)
        return json.dumps({"action": self.action,
                           "queries": [] if self.action == "clarify" else ["guests register"],
                           "clarification": "Which workshop?" if self.action == "clarify" else ""})

    def complete_cited_reply(self, prompt):
        self.draft = prompt
        return '{"answer":"Guests register at the river desk.","sources":[1]}'

    def complete_support_verdict(self, prompt):
        return "SUPPORTED"


@pytest.mark.parametrize("action", ["answer", "compare", "steps", "explain", "clarify"])
def test_planning_sees_metadata_and_generation_only_the_selected_procedure(action):
    docs = {"guide.txt": "Guests register at the river desk."}
    model = SelectingModel(action)
    runtime = AssistantRuntime(CitedSynthesis(model))
    result = runtime.turn(("s",), "Where do workshop guests register?", EvidenceIndex(Corpus.build(docs), docs))
    assert result.result.status == "answered"
    assert model.plan_data["skills"] == [s.metadata() for s in SKILLS.values()]
    assert all(set(item) == {"name", "description"} for item in model.plan_data["skills"])
    assert SKILLS[action].instructions in model.draft.system
    for name, skill in SKILLS.items():
        if name != action:
            assert skill.instructions not in model.draft.system
    with pytest.raises(TypeError):
        runtime.skills["answer"] = SKILLS["steps"]


def test_restricted_skill_cannot_call_search_or_generation():
    class Index:
        snapshot = "v1"
        chunks = ()

        def search(self, query, k):
            pytest.fail("search must be blocked before index execution")

    restricted = Skill("answer", "Answer using prior context.", "Use verified prior sources.",
                       frozenset({"prior_sources"}))
    model = SelectingModel("answer")
    runtime = AssistantRuntime(CitedSynthesis(model), skills={"answer": restricted})
    result = runtime.turn(("s",), "Where to register?", Index())
    assert result.result.reason == "skill_tool_unavailable"
    assert result.retrieval_passes == 0 and result.generations == 1
    assert model.draft is None and not result.sources


def test_search_only_skill_uses_search_even_when_collection_is_small():
    docs = {"guide.txt": "Guests register at the river desk."}
    evidence = EvidenceIndex(Corpus.build(docs), docs)

    class Index:
        snapshot = evidence.snapshot
        chunks = evidence.chunks

        def __init__(self):
            self.queries = []

        def search(self, query, k):
            self.queries.append(query)
            return evidence.search(query, k)

    index = Index()
    restricted = Skill("answer", "Search before answering.", "Use searched evidence.",
                       frozenset({"search"}))
    result = AssistantRuntime(CitedSynthesis(SelectingModel("answer")),
                              skills={"answer": restricted}).turn(("s",), "registration?", index)
    assert result.result.status == "answered" and index.queries == ["guests register"]


def test_invalid_skill_configuration_is_rejected_at_construction():
    with pytest.raises(ValueError):
        Skill("answer", "Answer", "Procedure", frozenset({"execute"}))
    with pytest.raises(ValueError):
        AssistantRuntime(CitedSynthesis(SelectingModel("answer")), skills={"answer": SKILLS["steps"]})
