"""New neutral contracts for a deterministic veto on the isolated research route."""

import json

import pytest

from aegisrag.semantic_support import check_translated_source


class StubModel:
    def __init__(self, translated: str, verdict: str = "SUPPORTED"):
        self.translated = translated
        self.verdict = verdict
        self.calls = []

    def complete_source_translation(self, prompt: str) -> str:
        self.calls.append("translate")
        return json.dumps({"S1": self.translated})

    def complete_source_choice(self, prompt: str) -> str:
        self.calls.append("verify")
        return self.verdict


@pytest.mark.parametrize(("query", "source", "translated"), [
    ("At what time does the teal gallery close on Fridays?",
     "紫色展厅每周五开放到20:30。",
     "The purple gallery is open until 20:30 every Friday."),
    ("How far ahead must a geology class of 17 register?",
     "人数达到18人的地质课须提前三天登记。",
     "A geology class of 18 must register three days in advance."),
    ("During a network outage, should the cabinet stay closed?",
     "若发生停电，柜子须保持关闭。",
     "During a power outage, the cabinet must remain closed."),
    ("What is the current beacon battery level?",
     "航标记录每80分钟同步一次。",
     "Beacon records are synchronized every 80 minutes."),
])
def test_explicit_object_or_condition_mismatch_vetoes_false_support(query, source, translated):
    model = StubModel(translated)
    case = {"id": "negative", "tag": "neutral", "source": source,
            "candidate": source, "query": query, "expected_supported": False}
    result = check_translated_source(case, model)
    assert result["verdict"] == "UNSUPPORTED" and result["reason"] == "anchor_mismatch"
    assert result["model_calls"] == 1 and model.calls == ["translate"]


@pytest.mark.parametrize(("query", "source", "translated"), [
    ("At what time does the teal gallery close on Fridays?",
     "青绿色展厅每周五开放到20:30。",
     "The teal gallery is open until 20:30 every Friday."),
    ("How far ahead must a geology class of 18 register?",
     "人数达到18人的地质课须提前三天登记。",
     "A geology class of 18 must register three days in advance."),
    ("How should the M8 sensor be cleaned?",
     "M8传感器仅可用软刷清理。",
     "The M8 sensor may only be cleaned with a soft brush."),
])
def test_matching_anchors_allow_independent_support_decision(query, source, translated):
    model = StubModel(translated)
    case = {"id": "positive", "tag": "neutral", "source": source,
            "candidate": source, "query": query, "expected_supported": True}
    result = check_translated_source(case, model)
    assert result["verdict"] == "SUPPORTED" and result["passed"]
    assert model.calls == ["translate", "verify"]


def test_empty_or_untranslated_anchor_cannot_pass_a_support_label():
    source = "若发生停电，柜子须保持关闭。"
    model = StubModel("During an outage, the cabinet must remain closed.")
    case = {"id": "condition", "tag": "neutral", "source": source,
            "candidate": source, "query": "During a power outage, should the cabinet stay closed?",
            "expected_supported": False}
    result = check_translated_source(case, model)
    assert result["reason"] == "anchor_mismatch" and result["model_calls"] == 1
