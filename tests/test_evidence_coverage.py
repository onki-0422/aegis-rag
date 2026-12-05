import json

import pytest

from aegisrag.assistant import AssistantRuntime
from aegisrag.contracts import Budget
from aegisrag.coverage import CoverageReport
from aegisrag.model_io import completion_timeout, turn_deadline
from aegisrag.request_parts import plan_parts
from aegisrag.retrieval.lexical import Chunk, Hit
from aegisrag.synthesis import CitedSynthesis


def requested_parts(*clauses):
    return plan_parts({"parts": [{"quote": clause, "lookup": clause} for clause in clauses]}, " ".join(clauses))


class CoverageModel:
    def __init__(self):
        self.assessments = []
        self.drafts = []

    def complete_turn_plan(self, prompt):
        return json.dumps({"action": "compare", "queries": ["duration", "sessions"],
                           "clarification": "", "facts": ["Cedar session duration", "Maple session duration"]})

    def complete_evidence_coverage(self, prompt):
        data = json.loads(prompt.user)
        self.assessments.append(data)
        ids = {p["text"]: p["id"] for p in data["passages"]}
        rows = []
        for i, text in enumerate(("Cedar sessions last two hours.", "Maple sessions last four hours."), 1):
            found = ids.get(text)
            rows.append({"id": i, "status": "supported" if found else "missing",
                         "sources": [found] if found else []})
        return json.dumps({"facts": rows})

    def complete_cited_reply(self, prompt):
        data = json.loads(prompt.user)
        self.drafts.append(data)
        return json.dumps({"answer": "Cedar sessions last two hours. Maple sessions last four hours.",
                           "sources": [1, 2]})

    def complete_support_verdict(self, prompt):
        return "SUPPORTED"


class IncompleteIndex:
    snapshot = "v1"
    chunks = tuple(Chunk(str(i), f"{i}.txt", "v1", 0, len(t), t) for i, t in enumerate((
        "Cedar sessions last two hours.", "Maple sessions last four hours.",
        "Masks are green.", "The counter faces north.", "No food is allowed.")))

    def __init__(self):
        self.queries = []

    def search(self, query, k):
        self.queries.append(query)
        chunk = self.chunks[1] if query == "Maple session duration" else self.chunks[0]
        return [Hit(chunk, 1.0, "fixture")]


def test_small_collection_is_not_disclosed_before_requested_questions_are_frozen():
    class SourceFreePlanner(CoverageModel):
        def complete_turn_plan(self, prompt):
            data = json.loads(prompt.user)
            assert "available_passages" not in data
            assert "Cedar sessions last two hours." not in prompt.user
            return super().complete_turn_plan(prompt)

    class SmallIndex(IncompleteIndex):
        chunks = IncompleteIndex.chunks[:2]

    runtime = AssistantRuntime(CitedSynthesis(SourceFreePlanner()))
    runtime.turn(("s",), "Compare Cedar and Maple duration.", SmallIndex())
    result = runtime.turn(("s",), "And how do they compare?", SmallIndex())
    assert result.result.status == "answered"
    assert all(f.status == "supported" for f in result.evidence_coverage.facts)


def test_missing_comparison_side_gets_one_targeted_search_before_answer():
    model, index = CoverageModel(), IncompleteIndex()
    result = AssistantRuntime(CitedSynthesis(model)).turn(("s",), "Compare the two session lengths.", index)
    assert result.result.status == "answered"
    assert index.queries == ["duration", "sessions", "Maple session duration"]
    assert len(model.assessments) == 2 and result.retrieval_passes == 3
    assert all(f["status"] == "supported" for f in model.drafts[-1]["coverage"]["facts"])
    assert len(result.sources) == 2
    assert result.evidence_coverage.facts[1].source_ids == ("1",)


def test_coverage_excerpts_bind_to_the_numbered_passage():
    hits = [Hit(chunk, 1.0, "fixture") for chunk in IncompleteIndex.chunks[:2]]
    excerpt = {"source": 2, "quote": "four hours"}
    rows = [{"id": 1, "evidence": [excerpt], "status": "supported"},
            {"id": 2, "evidence": [], "status": "missing"}]
    questions = requested_parts("Maple duration?", "Maple opening time?")
    report = CoverageReport.parse(json.dumps({"facts": rows}), questions, hits)
    assert [fact.source_ids for fact in report.facts] == [("1",), ()]
    chosen, bounded = report.select(hits)
    assert bounded.for_generation(chosen)["facts"][0]["excerpts"] == [{"source": 1, "quote": "four hours"}]
    assert "excerpts" not in bounded.to_wire()["facts"][0]
    excerpt["source"] = 1
    with pytest.raises(ValueError, match="referenced passage"):
        CoverageReport.parse(json.dumps({"facts": rows}), questions, hits)


def test_multiple_exact_excerpts_from_the_same_passage_use_one_context_slot():
    hits = [Hit(IncompleteIndex.chunks[0], 1.0, "fixture")]
    parts = requested_parts("Where and for how long?")
    evidence = [{"source": 1, "quote": "Cedar sessions"}, {"source": 1, "quote": "two hours"}]
    raw = json.dumps({"facts": [{"id": 1, "evidence": evidence, "status": "supported"}]})
    report = CoverageReport.parse(raw, parts, hits)
    assert report.facts[0].source_ids == ("0",)
    assert report.for_generation(hits)["facts"][0]["excerpts"] == evidence


def test_direct_partial_preserves_the_source_subject_and_checks_the_delivered_wording():
    sentence = "The trail tour lasts forty minutes."
    text = sentence + " Radios are collected at reception."
    hit = Hit(Chunk("a", "trail.txt", "v1", 0, len(text), text), 1.0, "fixture")
    facts = [{"id": 1, "evidence": [{"source": 1, "quote": sentence}], "status": "supported"},
             {"id": 2, "evidence": [], "status": "missing"}]
    report = CoverageReport.parse(json.dumps({"facts": facts}), requested_parts("Duration?", "What is the radio deposit?"), [hit])

    class Model:
        def complete_cited_reply(self, prompt):
            pytest.fail("the supported tour duration must stay attached to the tour")

        def complete_support_verdict(self, prompt):
            assert "goal" not in json.loads(prompt.user)["conversation_state"]
            self.checked = json.loads(prompt.user)["proposal"]
            return "SUPPORTED"

    model = Model()
    synthesis = CitedSynthesis(model)
    reply = synthesis.answer_turn("How long is it and what is the deposit?", [hit],
                                  {"coverage": report.for_generation([hit]),
                                   "conversation_state": {"objects": ["trail"], "goal": "radio rental"}}, "")
    assert reply.message == model.checked["answer"] and model.checked["sources"] == [1]
    assert reply.message.startswith(sentence) and "What is the radio deposit?" in reply.message
    assert synthesis.last_generations == 1


def test_missing_detail_remains_a_gap_without_repeated_search():
    class MissingIndex(IncompleteIndex):
        def search(self, query, k):
            self.queries.append(query)
            return [Hit(self.chunks[0], 1.0, "fixture")]

    class PartialModel(CoverageModel):
        def complete_cited_reply(self, prompt):
            data = json.loads(prompt.user)
            self.drafts.append(data)
            assert data["coverage"]["facts"][1]["status"] == "missing"
            return json.dumps({"answer": "Cedar sessions last two hours. Maple duration is unconfirmed.",
                               "sources": [1]})

    model, index = PartialModel(), MissingIndex()
    result = AssistantRuntime(CitedSynthesis(model)).turn(("s",), "Compare the sessions.", index)
    assert result.result.status == "answered" and "unconfirmed" in result.message
    assert index.queries.count("Maple session duration") == 1
    assert result.evidence_coverage.facts[1].status == "missing"
    assert len(model.assessments) == 2


def test_small_complete_collection_does_not_repeat_a_missing_fact_search():
    class SmallIndex(IncompleteIndex):
        chunks = IncompleteIndex.chunks[:1]

        def search(self, query, k):
            pytest.fail("the complete collection was already read")

    class PartialModel(CoverageModel):
        def complete_cited_reply(self, prompt):
            return '{"answer":"Cedar sessions last two hours. Maple is unconfirmed.","sources":[1]}'

    model = PartialModel()
    result = AssistantRuntime(CitedSynthesis(model)).turn(("s",), "Compare the sessions.", SmallIndex())
    assert result.result.status == "answered" and result.retrieval_passes == 1
    assert len(model.assessments) == 1


def test_read_and_generation_caps_skip_supplement_and_preserve_missing_status():
    class PartialModel(CoverageModel):
        def complete_cited_reply(self, prompt):
            data = json.loads(prompt.user)
            assert data["coverage"]["facts"][1]["status"] == "missing"
            return '{"answer":"Cedar sessions last two hours. Maple is unconfirmed.","sources":[1]}'

    index = IncompleteIndex()
    result = AssistantRuntime(CitedSynthesis(PartialModel())).turn(
        ("s",), "Compare the sessions.", index, Budget(5, 1, 4))
    assert result.result.status == "answered" and index.queries == ["duration"]
    assert result.generations == 4 and result.retrieval_passes == 1
    assert result.evidence_coverage.facts[1].status == "missing"


@pytest.mark.parametrize("rows", [
    [{"id": 1, "status": "supported", "sources": [99]}, {"id": 2, "status": "missing", "sources": []}],
    [{"id": True, "status": "supported", "sources": [1]}, {"id": 2, "status": "missing", "sources": []}],
    [{"id": 1, "status": "missing", "sources": [1]}, {"id": 2, "status": "missing", "sources": []}],
    [{"id": 1, "status": "supported", "sources": [1]}],
])
def test_invalid_coverage_cannot_publish_or_trigger_supplement(rows):
    class InvalidModel(CoverageModel):
        def complete_evidence_coverage(self, prompt):
            return json.dumps({"facts": rows})

        def complete_cited_reply(self, prompt):
            pytest.fail("invalid assessment must not reach generation")

    index = IncompleteIndex()
    result = AssistantRuntime(CitedSynthesis(InvalidModel())).turn(("s",), "Compare.", index)
    assert result.result.reason == "invalid_provider_data" and not result.sources
    assert index.queries == ["duration", "sessions"]
    assert result.evidence_coverage is None and result.conversation_state is None


def test_conflicting_sources_and_generation_limit_are_reported_explicitly():
    hits = [Hit(c, 1.0, "fixture") for c in IncompleteIndex.chunks]
    questions = requested_parts("Cedar duration", "Maple duration", "Third detail")
    report = CoverageReport.parse(json.dumps({"facts": [
        {"id": 1, "status": "conflicting", "sources": [1, 2]},
        {"id": 2, "status": "supported", "sources": [3, 4]},
        {"id": 3, "status": "supported", "sources": [5]}]}), questions, hits)
    selected, bounded = report.select(hits)
    assert len(selected) == 4
    assert bounded.facts[0].status == "conflicting"
    assert bounded.facts[2].status == "missing" and bounded.facts[2].reason == "context_limit"
    payload = bounded.for_generation(selected)
    assert payload["facts"][0]["source_ids"] == [1, 2]


def test_conflict_reaches_generation_without_a_definite_selected_value():
    class ConflictModel(CoverageModel):
        def complete_turn_plan(self, prompt):
            return '{"action":"answer","queries":["duration"],"clarification":"","facts":["Cedar duration"]}'

        def complete_evidence_coverage(self, prompt):
            return '{"facts":[{"id":1,"status":"conflicting","sources":[1,2]}]}'

        def complete_cited_reply(self, prompt):
            data = json.loads(prompt.user)
            assert data["coverage"]["facts"][0]["status"] == "conflicting"
            return json.dumps({"answer": "The Cedar duration sources disagree: two hours versus three hours.",
                               "sources": [1, 2]})

    class Index:
        snapshot = "v1"
        chunks = (IncompleteIndex.chunks[0], Chunk("other", "other.txt", "v1", 0, 32,
                                                  "Cedar sessions last three hours."))

    result = AssistantRuntime(CitedSynthesis(ConflictModel())).turn(("s",), "Cedar duration?", Index())
    assert result.result.status == "answered" and "disagree" in result.message
    assert result.evidence_coverage.facts[0].status == "conflicting"
    assert len(result.sources) == 2


def test_deadline_prevents_more_reads_and_does_not_leak_into_the_next_turn(monkeypatch):
    from aegisrag import model_io

    now = [0.0]
    monkeypatch.setattr(model_io, "perf_counter", lambda: now[0])

    class SlowModel(CoverageModel):
        def complete_turn_plan(self, prompt):
            result = super().complete_turn_plan(prompt)
            now[0] = 2.0
            return result

    index = IncompleteIndex()
    result = AssistantRuntime(CitedSynthesis(SlowModel()), timeout_seconds=1).turn(("s",), "Compare.", index)
    assert result.result.reason == "provider_timeout" and index.queries == []
    assert result.generations == 1 and not result.sources
    assert completion_timeout(7) == 7
    with turn_deadline(1):
        assert completion_timeout(7) == 1


def test_repeated_fact_query_expands_candidates_instead_of_repeating_top_four():
    class SameQueryModel(CoverageModel):
        def complete_turn_plan(self, prompt):
            return json.dumps({"action": "compare", "queries": ["Cedar session duration", "Maple session duration"],
                               "clarification": "", "facts": [
                                   "Cedar session duration", "Maple session duration"]})

    class DeepIndex(IncompleteIndex):
        def __init__(self):
            super().__init__()
            self.depths = []

        def search(self, query, k):
            self.queries.append(query)
            return [Hit(self.chunks[0], 1.0, "fixture")]

        def search_candidates(self, query, k):
            self.depths.append((query, k))
            return [Hit(self.chunks[1], 1.0, "deeper")]

    from aegisrag.execution import ObservedIndex

    index = DeepIndex()
    result = AssistantRuntime(CitedSynthesis(SameQueryModel())).turn(("s",), "Compare.", ObservedIndex(index))
    assert result.result.status == "answered" and len(result.sources) == 2
    assert index.queries == ["Cedar session duration", "Maple session duration"]
    assert index.depths == [("Maple session duration", 8)]
    assert result.retrieval_passes == 3


def test_no_candidate_api_skips_an_identical_query_retry():
    class Model(CoverageModel):
        def complete_turn_plan(self, prompt):
            return json.dumps({"action": "compare", "queries": ["Maple session duration"],
                               "clarification": "", "facts": ["Cedar session duration", "Maple session duration"]})

        def complete_cited_reply(self, prompt):
            return '{"answer":"Cedar sessions last two hours. Maple is unconfirmed.","sources":[1]}'

    class Index(IncompleteIndex):
        def search(self, query, k):
            self.queries.append(query)
            return [Hit(self.chunks[0], 1.0, "fixture")]

    index = Index()
    result = AssistantRuntime(CitedSynthesis(Model())).turn(("s",), "Compare.", index)
    assert result.result.status == "answered" and result.retrieval_passes == 1
    assert index.queries == ["Maple session duration"]
    assert result.evidence_coverage.facts[1].status == "missing"


def test_model_transport_timeout_is_clamped_to_remaining_turn_time(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import aegisrag.adapters.llama_cpp as adapter
    from aegisrag import model_io
    from aegisrag.model_io import ChatPrompt

    monkeypatch.setattr(model_io, "perf_counter", lambda: 10.0)
    model_path, executable = tmp_path / "model.gguf", tmp_path / "fixture.exe"
    model_path.write_bytes(b"fixture")
    executable.write_bytes(b"fixture")
    timeouts = []

    def run(command, **kwargs):
        timeouts.append(kwargs["timeout"])
        return SimpleNamespace(stdout=b"SUPPORTED", stderr=b"")

    monkeypatch.setattr(adapter.subprocess, "run", run)
    model = adapter.LocalChat(executable, model_path, "fixture")
    with turn_deadline(4):
        assert model.complete_support_verdict(ChatPrompt.from_data("Judge", {})) == "SUPPORTED"
    assert timeouts == [4.0]
