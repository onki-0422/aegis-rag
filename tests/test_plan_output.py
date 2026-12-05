import json
import re

import pytest

from aegisrag.model_io import PLAN_GRAMMAR
from aegisrag.planning import TurnPlan
from aegisrag.request_parts import plan_parts


def test_plan_generation_cannot_spend_output_budget_on_structural_padding():
    # This GBNF character class uses the same whitespace syntax as Python regex.
    padding = next(line.removeprefix("ws ::= ") for line in PLAN_GRAMMAR.splitlines()
                   if line.startswith("ws ::= "))
    assert re.fullmatch(padding, "")
    assert re.fullmatch(padding, " ")
    assert re.fullmatch(padding, "\n " * 256) is None


@pytest.mark.parametrize("lookup", ["gallery timetable", "private search for a shipment"])
def test_private_lookup_preserves_attributed_condition_and_unicode_span(lookup):
    question = "🌿仅限上午，开放多久？门票呢？"
    parts = [{"quote": "🌿仅限上午，开放多久？", "lookup": lookup},
             {"quote": "门票呢？", "lookup": "admission fee"}]
    body = {"action": "answer", "queries": [lookup], "clarification": "", "parts": parts}
    plan = TurnPlan.parse(json.dumps(body, ensure_ascii=False), question)
    assert "".join(part.wording for part in plan.parts) == question
    for part in plan.parts:
        start, end = part.span
        assert question[start:end] == part.attribution()["question"]
    parts[0]["quote"] = "开放多久？"
    fallback = TurnPlan.parse(json.dumps(body, ensure_ascii=False), question)
    assert [part.wording for part in fallback.parts] == [question]


def test_repeated_words_bind_in_order_and_reordered_or_legacy_text_is_never_attributed():
    question = "Open? Open?"
    clauses = [{"quote": "Open?", "lookup": "first"}, {"quote": "Open?", "lookup": "second"}]
    parts = plan_parts({"parts": clauses}, question)
    assert [part.span for part in parts] == [(0, 6), (6, 11)]
    reversed_clauses = [{"quote": "price?", "lookup": "fee"}, {"quote": "when,", "lookup": "time"}]
    fallback = plan_parts({"parts": reversed_clauses}, "when, price?")
    assert [part.wording for part in fallback] == ["when, price?"]
    legacy = plan_parts({"facts": ["unrelated transaction"]}, question)
    assert legacy[0].attribution() == {"question": "", "request_span": None}


def test_source_boundaries_keep_conditions_and_split_independent_requests():
    question = "If the greenhouse is lit, when can I enter? Is storage available?"
    plan = {"action": "answer", "queries": ["greenhouse entry", "storage"], "clarification": "",
            "requested_values": [None, "greenhouse entry", "storage"]}
    parts = TurnPlan.parse(json.dumps(plan), question).parts
    assert [part.wording for part in parts] == ["If the greenhouse is lit, when can I enter? ",
                                                "Is storage available?"]
    plan["requested_values"] = [None, "entry time"]
    joined = TurnPlan.parse(json.dumps(plan), "If lit, when can I enter?").parts
    assert [part.wording for part in joined] == ["If lit, when can I enter?"]
    with pytest.raises(ValueError):
        TurnPlan.parse(json.dumps(plan), question)


@pytest.mark.parametrize(("question", "expected"), [
    ("Unless the flag is raised, is entry allowed?", ["Unless the flag is raised, is entry allowed?"]),
    ("如果下雪，可以开放吗？材料是什么？", ["如果下雪，可以开放吗？", "材料是什么？"]),
    ("Which flag is raised, where can I enter?", ["Which flag is raised, ", "where can I enter?"]),
])
def test_conditional_prefix_cannot_be_converted_to_a_separate_evidence_claim(question, expected):
    values = ["flag status", "entry", "material"] if question.startswith("如果") else ["flag status", "entry"]
    parts = plan_parts({"requested_values": values}, question)
    assert [part.wording for part in parts] == expected
