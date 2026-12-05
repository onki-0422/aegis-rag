import json
import sqlite3

import pytest

from aegisrag.assistant import AssistantRuntime
from aegisrag.contracts import Budget
from aegisrag.conversation_state import ConversationState
from aegisrag.conversation_store import ConversationStore
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.synthesis import CitedSynthesis


class StatefulModel:
    def __init__(self):
        self.plans = []
        self.replies = []
        self.update = {"topic": "continue", "goal": "Choose a room",
                       "objects": ["Cedar room"], "constraints": [
                           {"name": "setting", "value": "indoors", "quote": "indoors"}]}

    def complete_turn_plan(self, prompt):
        self.plans.append(json.loads(prompt.user))
        return json.dumps({"action": "answer", "queries": [], "clarification": "",
                           "state": self.update})

    def complete_cited_reply(self, prompt):
        data = json.loads(prompt.user)
        self.replies.append(data)
        return json.dumps({"answer": data["passages"][0]["text"], "sources": [1]})

    def complete_support_verdict(self, prompt):
        return "SUPPORTED"


def test_implicit_followup_inherits_selection_until_a_quoted_reselection_or_topic_switch():
    state = ConversationState(goal="Find a reading stand", objects=("Birch", "map"))
    update = {"topic": "continue", "goal": "Check the holder", "constraints": [],
              "objects": {"names": ["Flint", "map"], "quote": "use Flint"}}
    corrected = state.propose(update, "Actually, use Flint.", ())
    carried = corrected.propose({**update, "objects": None}, "And which holder?", ())
    assert carried.objects == ("Flint", "map")
    assert carried.propose({**update, "topic": "new", "objects": None}, "New question.", ()).objects == ()
    with pytest.raises(ValueError, match="selection quote"):
        carried.propose(update, "Which holder?", ())


def test_state_corrects_user_conditions_and_survives_history_window_and_restart(tmp_path):
    docs = {"rooms.txt": "Cedar room supports indoor visits. Maple room supports outdoor visits."}
    index = EvidenceIndex(Corpus.build(docs), docs)
    model = StatefulModel()
    path = tmp_path / "conversation.sqlite"
    runtime = AssistantRuntime(CitedSynthesis(model), store=ConversationStore(path))
    first = runtime.turn(("user", "kb", "v1", "s"), "Cedar room, indoors please.", index)
    assert first.result.status == "answered"
    model.update = {"topic": "continue", "goal": "Choose a room", "objects": ["Maple room"],
                    "constraints": [{"name": "setting", "value": "outdoors", "quote": "outdoors"}]}
    second = runtime.turn(("user", "kb", "v1", "s"),
                          "Correction, Maple room and outdoors.", index)
    assert second.result.status == "answered"
    for _ in range(4):
        assert runtime.turn(("user", "kb", "v1", "s"), "Explain the choice.", index).result.status == "answered"
    reopened = AssistantRuntime(CitedSynthesis(model), store=ConversationStore(path))
    assert reopened.turn(("user", "kb", "v1", "s"), "Continue.", index).result.status == "answered"
    state = model.plans[-1]["conversation_state"]
    assert state["objects"] == ["Maple room"]
    assert state["user_constraints"] == [{"name": "setting", "value": "outdoors", "quote": "outdoors"}]
    assert "evidence_ids" not in state
    synthesis_state = model.replies[-1]["conversation_state"]
    assert synthesis_state["evidence_ids"] == list(second.conversation_state.evidence_ids)
    assert synthesis_state["evidence_ids"] and synthesis_state["objects"] == ["Maple room"]
    reopened.reset(("user", "kb", "v1", "s"))
    model.update["constraints"] = []
    reopened.turn(("user", "kb", "v1", "s"), "Choose Maple room.", index)
    assert model.plans[-1]["conversation_state"]["user_constraints"] == []


def test_topic_switch_discards_old_goal_context_and_source_reuse(tmp_path):
    docs = {"guide.txt": "Cedar room is blue. Star maps can be borrowed for three days."}
    index = EvidenceIndex(Corpus.build(docs), docs)
    model, path = StatefulModel(), tmp_path / "conversation.sqlite"
    runtime = AssistantRuntime(CitedSynthesis(model), store=ConversationStore(path))
    key = ("reader", "kb", "version", "s")
    first = runtime.turn(key, "Cedar room indoors.", index)
    model.update = {"topic": "new", "goal": "Borrow a star map", "objects": ["star map"], "constraints": []}
    second = runtime.turn(key, "New topic: borrow a star map.", index)
    assert second.result.status == "answered"
    assert second.conversation_state.topic_id != first.conversation_state.topic_id
    assert model.replies[-1]["history"] == []
    assert model.replies[-1]["conversation_state"]["user_constraints"] == []
    _, saved = ConversationStore(path).load(key, index)
    assert len(saved) == 1 and saved[0].state.objects == ("star map",)
    model.update["topic"] = "continue"
    runtime.turn(key, "How long?", index)
    assert model.plans[-1]["conversation_state"]["goal"] == "Borrow a star map"
    assert len(model.plans[-1]["history"]) == 1


@pytest.mark.parametrize("constraint", [
    {"name": "setting", "value": "indoors", "quote": "indoors"},
    {"name": "setting", "value": "outdoors", "quote": "indoors"},
])
def test_unsupported_constraint_update_cannot_publish_or_replace_state(tmp_path, constraint):
    index = EvidenceIndex(Corpus.build({"guide.txt": "The room is blue."}),
                          {"guide.txt": "The room is blue."})
    model = StatefulModel()
    model.update["constraints"] = []
    path, key = tmp_path / "conversation.sqlite", ("reader", "kb", "version", "s")
    store = ConversationStore(path)
    runtime = AssistantRuntime(CitedSynthesis(model), store=store)
    assert runtime.turn(key, "Cedar room.", index).result.status == "answered"
    before = store.load(key, index)[1]
    model.update["constraints"] = [constraint]
    result = runtime.turn(key, "Explain it.", index)
    assert result.result.reason == "invalid_provider_data" and result.conversation_state is None
    assert store.load(key, index)[1] == before


def test_legacy_rows_restore_and_pending_choice_is_application_derived(tmp_path):
    class Empty:
        snapshot = "v1"
        chunks = ()

        def search(self, query, k):
            return []

    class Clarifier(StatefulModel):
        def complete_turn_plan(self, prompt):
            self.plans.append(json.loads(prompt.user))
            return json.dumps({"action": "clarify", "queries": [], "clarification": "Which room?",
                               "state": {"topic": "continue", "goal": "Choose a room",
                                         "objects": [], "constraints": []}})

    path, key = tmp_path / "conversation.sqlite", ("reader", "kb", "version", "s")
    store = ConversationStore(path)
    runtime = AssistantRuntime(CitedSynthesis(Clarifier()), store=store)
    reply = runtime.turn(key, "Where is it?", Empty())
    assert reply.result.reason == "needs_clarification"
    assert reply.conversation_state.pending_choice == "Which room?"
    assert reply.conversation_state.evidence_ids == ()
    with sqlite3.connect(path) as db:
        row = json.loads(db.execute("SELECT exchanges FROM conversations").fetchone()[0])
        del row[0]["state"]
        db.execute("UPDATE conversations SET exchanges=?", (json.dumps(row),))
    _, restored = ConversationStore(path).load(key, Empty())
    assert restored[0].state == ConversationState()


def test_state_evidence_ids_come_from_final_checked_citations():
    docs = {"guide.txt": "The room is blue."}
    index = EvidenceIndex(Corpus.build(docs), docs)
    model = StatefulModel()
    model.update["constraints"] = []
    reply = AssistantRuntime(CitedSynthesis(model)).turn(("s",), "Cedar room.", index)
    assert reply.conversation_state.evidence_ids == tuple(c.chunk_id for c in reply.result.citations)
    wire = reply.conversation_state.to_wire()
    wire["schema_version"] = True
    with pytest.raises(ValueError):
        ConversationState.from_wire(wire)


def test_dedicated_state_step_sees_only_user_context_and_respects_call_budget():
    class Dedicated(StatefulModel):
        def __init__(self):
            super().__init__()
            self.state_inputs = []
            self.update["constraints"] = []

        def complete_conversation_state(self, prompt):
            data = json.loads(prompt.user)
            self.state_inputs.append(data)
            assert set(data) == {"current_question", "conversation_state"}
            return json.dumps(self.update)

        def complete_turn_plan(self, prompt):
            self.plans.append(json.loads(prompt.user))
            return '{"action":"answer","queries":[],"clarification":""}'

    docs = {"guide.txt": "The room is blue."}
    index = EvidenceIndex(Corpus.build(docs), docs)
    model = Dedicated()
    runtime = AssistantRuntime(CitedSynthesis(model))
    result = runtime.turn(("s",), "Cedar room.", index)
    assert model.state_inputs[0]["conversation_state"] == ConversationState().user_context()
    assert result.generations == 4 and model.plans[-1]["conversation_state"]["objects"] == ["Cedar room"]
    assert result.conversation_state.objects == ("Cedar room",)
    state_calls, plan_calls = len(model.state_inputs), len(model.plans)
    limited = runtime.turn(("limited",), "Cedar room.", index, Budget(3, 1, 2))
    assert limited.generations == 0 and limited.result.reason == "generation_budget"
    assert len(model.state_inputs) == state_calls and len(model.plans) == plan_calls
    basic = runtime.turn(("basic",), "Cedar room.", index, Budget(4, 1, 3))
    assert basic.generations == 3 and basic.conversation_state.objects == ("Cedar room",)
    assert len(model.plans) == plan_calls


def test_new_topic_filters_copied_old_condition_but_rejects_unproven_new_detail():
    initial = ConversationState().propose(
        {"topic": "continue", "goal": "Choose a room", "objects": ["Cedar room"], "constraints": [
            {"name": "setting", "value": "indoors", "quote": "indoors"}]},
        "Cedar room, indoors.", ())
    changed = initial.propose(
        {"topic": "new", "goal": "Borrow a map", "objects": ["map"],
         "constraints": [c.to_wire() for c in initial.user_constraints]},
        "New topic: borrow a map.", ())
    assert changed.user_constraints == () and changed.topic_id != initial.topic_id
    with pytest.raises(ValueError, match="not supplied"):
        initial.propose({"topic": "new", "goal": "Borrow a map", "objects": ["map"],
                         "constraints": [{"name": "time", "value": "today", "quote": "today"}]},
                        "Borrow a map.", ())


def test_legacy_history_is_available_to_planner_during_first_state_upgrade(tmp_path):
    class Dedicated(StatefulModel):
        def complete_conversation_state(self, prompt):
            context = json.loads(prompt.user)["conversation_state"]
            assert context["goal"] == "Where is Cedar room?"
            return json.dumps({"topic": "continue", "goal": "Find Cedar room",
                               "objects": ["Cedar room"], "constraints": []})

        def complete_turn_plan(self, prompt):
            self.plans.append(json.loads(prompt.user))
            return '{"action":"explain","queries":[],"clarification":""}'

    path, key = tmp_path / "conversation.sqlite", ("reader", "kb", "version", "s")
    docs = {"guide.txt": "Cedar room is blue."}
    index = EvidenceIndex(Corpus.build(docs), docs)
    legacy = StatefulModel()
    legacy.update["constraints"] = []
    AssistantRuntime(CitedSynthesis(legacy), store=ConversationStore(path)).turn(
        key, "Where is Cedar room?", index)
    with sqlite3.connect(path) as db:
        rows = json.loads(db.execute("SELECT exchanges FROM conversations").fetchone()[0])
        del rows[0]["state"]
        db.execute("UPDATE conversations SET exchanges=?", (json.dumps(rows),))
    upgraded = Dedicated()
    reply = AssistantRuntime(CitedSynthesis(upgraded), store=ConversationStore(path)).turn(
        key, "Explain it.", index)
    assert reply.result.status == "answered"
    assert upgraded.plans[-1]["history"][0]["question"] == "Where is Cedar room?"
