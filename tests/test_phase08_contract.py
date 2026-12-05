import time

import pytest

from aegisrag.intent import (
    DecisionEngine,
    DecisionInput,
    IntentDecision,
)


def _request(question):
    return DecisionInput("reader", "workspace-a", "kb-a", "session-a", question,
                         "snapshot-a")


@pytest.mark.parametrize(("question", "expected"), [
    ("What cable does the lantern use?", "knowledge_qa"),
    ("Where is my order status?", "order_status"),
    ("Hello", "small_talk"),
    ("Please connect me to a human agent.", "human_escalation"),
    ("Please arrange something.", "unknown"),
])
def test_rules_default_is_typed_key_free_and_uncalibrated(question, expected):
    request = _request(question)
    outcome = DecisionEngine().decide(request)
    assert outcome.request is request
    assert outcome.decision.intent == expected
    assert outcome.provider_id == "rules-v1"
    assert outcome.attempted_provider_id == "rules-v1"
    assert outcome.decision.confidence is None
    assert outcome.decision.calibration_id is None
    assert outcome.fallback_reason is None
    wire = outcome.to_wire()
    assert wire["schema_version"] == 1 and wire["intent"] == expected
    assert question not in str(wire)
    assert "workspace-a" not in str(wire)


def test_provider_switch_preserves_exact_downstream_request():
    class Provider:
        provider_id = "fixture-calibrated-v1"

        def classify(self, request, *, deadline):
            seen.append(request)
            assert deadline > time.perf_counter()
            return IntentDecision(1, "knowledge_qa", 0.8, "neutral-calibration-v1")

    seen = []
    request = _request("What cable does the lantern use?")
    selected = DecisionEngine(primary=Provider()).decide(request)
    default = DecisionEngine().decide(request)
    assert selected.request is default.request is seen[0] is request
    assert selected.provider_id == "fixture-calibrated-v1"
    assert selected.decision.confidence == 0.8
    assert selected.to_wire()["calibration_id"] == "neutral-calibration-v1"


def test_timeout_error_late_and_invalid_result_fall_back_without_input_change():
    class Provider:
        provider_id = "fixture-v1"

        def __init__(self, mode):
            self.mode = mode

        def classify(self, request, *, deadline):
            seen.append(request)
            if self.mode == "timeout":
                raise TimeoutError("private provider detail")
            if self.mode == "error":
                raise RuntimeError("private provider detail")
            if self.mode == "late":
                time.sleep(0.01)
                return IntentDecision(1, "order_status")
            return {"intent": "order_status"}

    request = _request("What cable does the lantern use?")
    seen = []
    for mode, reason in (("timeout", "timeout"), ("error", "provider_error"),
                         ("late", "timeout"), ("invalid", "invalid_result")):
        result = DecisionEngine(primary=Provider(mode), timeout_seconds=0.001).decide(request)
        assert result.request is seen[-1] is request
        assert result.provider_id == "rules-v1"
        assert result.attempted_provider_id == "fixture-v1"
        assert result.fallback_reason == reason
        assert result.decision.intent == "knowledge_qa"
        assert "private provider detail" not in str(result.to_wire())


def test_failed_fallback_returns_unknown_without_leaking_exception():
    class BrokenRules:
        provider_id = "broken-rules-v1"

        def classify(self, request, *, deadline):
            raise RuntimeError("private fallback detail")

    result = DecisionEngine(fallback=BrokenRules()).decide(_request("Hello"))
    assert result.decision.intent == "unknown"
    assert result.provider_id == "decision-engine-v1"
    assert result.fallback_reason == "fallback_failed"
    assert "private fallback detail" not in str(result.to_wire())


def test_probability_requires_a_calibration_identity():
    with pytest.raises(ValueError, match="calibration"):
        IntentDecision(1, "knowledge_qa", 0.8)
    with pytest.raises(ValueError, match="calibration"):
        IntentDecision(1, "knowledge_qa", None, "claimed")
    with pytest.raises(ValueError, match="confidence"):
        IntentDecision(1, "knowledge_qa", float("nan"), "neutral-calibration-v1")
    with pytest.raises(ValueError, match="intent"):
        IntentDecision(1, "fictional")
