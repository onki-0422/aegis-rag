"""Neutral source-bound translation and alias contracts for research support."""

import hashlib
from dataclasses import replace

from aegisrag.semantic_support import VerifiedAlignment, check_verified_source


class StubVerifier:
    def __init__(self, verdict: str = "SUPPORTED"):
        self.verdict = verdict
        self.prompts = []

    def complete_source_choice(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.verdict

    def complete_support_verdict(self, prompt: str) -> str:
        return self.complete_source_choice(prompt)


def _case(query: str) -> dict:
    quote = "若停电，玻璃陈列柜须保持锁闭。"
    return {"id": "neutral", "tag": "source_bound", "source": "展区须知\n" + quote,
            "candidate": quote, "query": query, "expected_supported": True,
            "source_key": "workspace-a/exhibit.md"}


def _alignment(case: dict, *, aliases=()) -> VerifiedAlignment:
    return VerifiedAlignment(
        source_sha256=hashlib.sha256(case["source"].encode("utf-8")).hexdigest(),
        start=case["source"].index(case["candidate"]),
        end=case["source"].index(case["candidate"]) + len(case["candidate"]),
        translation="During a power outage, the glass display cabinet must remain locked.",
        aliases=aliases,
        source_key=case["source_key"],
    )


def test_explicit_source_bound_noun_alias_allows_independent_verdict():
    case = _case("During a power outage, must the glass display case remain locked?")
    model = StubVerifier()
    result = check_verified_source(case, model, _alignment(case, aliases=(("display case", "display cabinet"),)))
    assert result["passed"] and result["verdict"] == "SUPPORTED"
    assert result["model_calls"] == 1 and result["source_start"] == len("展区须知\n")
    assert len(model.prompts) == 1 and case["candidate"] in model.prompts[0]


def test_unlisted_object_or_condition_does_not_reach_verifier():
    for query in ("During a network outage, must the glass display case remain locked?",
                  "During a power outage, must the wooden display case remain locked?"):
        case = _case(query)
        case["expected_supported"] = False
        model = StubVerifier()
        result = check_verified_source(case, model,
                                       _alignment(case, aliases=(("display case", "display cabinet"),)))
        assert result["verdict"] == "UNSUPPORTED" and result["reason"] == "anchor_mismatch"
        assert result["model_calls"] == 0 and model.prompts == []


def test_stale_source_revision_or_wrong_span_rejects_before_model_call():
    case = _case("During a power outage, must the glass display case remain locked?")
    good = _alignment(case, aliases=(("display case", "display cabinet"),))
    for bad in (replace(good, source_sha256="0" * 64),
                replace(good, start=good.start + 1)):
        model = StubVerifier()
        result = check_verified_source(case, model, bad)
        assert result["reason"] == "alignment_invalid" and result["model_calls"] == 0


def test_alignment_cannot_cross_source_scope_with_identical_content():
    case = _case("During a power outage, must the glass display case remain locked?")
    alignment = _alignment(case, aliases=(("display case", "display cabinet"),))
    case["source_key"] = "workspace-b/exhibit.md"
    model = StubVerifier()
    result = check_verified_source(case, model, alignment)
    assert result["reason"] == "alignment_invalid" and result["model_calls"] == 0


def test_alias_cannot_hide_a_number_or_model_identifier():
    case = _case("During a power outage, must the N8 display case remain locked?")
    alignment = _alignment(case, aliases=(("N8 display case", "glass display cabinet"),))
    model = StubVerifier()
    result = check_verified_source(case, model, alignment)
    assert result["reason"] == "alignment_invalid" and result["model_calls"] == 0


def test_untrusted_translation_with_changed_negation_is_rejected():
    case = _case("During a power outage, must the glass display case remain locked?")
    good = _alignment(case, aliases=(("display case", "display cabinet"),))
    bad = replace(good,
                  translation="During a power outage, the glass display cabinet must not remain locked.")
    model = StubVerifier()
    result = check_verified_source(case, model, bad)
    assert result["reason"] == "alignment_invalid" and result["model_calls"] == 0


def test_how_many_is_question_scaffolding_not_a_source_fact():
    quote = "航线票在启用后六天内有效。"
    case = {"id": "duration", "tag": "neutral", "source_key": "routes/pass.md",
            "source": "有效期\n" + quote, "candidate": quote,
            "query": "For how many days after activation is the route pass valid?",
            "expected_supported": True}
    alignment = VerifiedAlignment(
        source_key=case["source_key"],
        source_sha256=hashlib.sha256(case["source"].encode()).hexdigest(),
        start=len("有效期\n"), end=len(case["source"]),
        translation="The route pass is valid for six days after activation.",
    )
    result = check_verified_source(case, StubVerifier(), alignment)
    assert result["passed"] and result["verdict"] == "SUPPORTED"
