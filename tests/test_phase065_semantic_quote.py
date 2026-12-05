"""Neutral contracts for optional multilingual source-sentence selection."""

import json

import pytest

from aegisrag.grounded import GroundedGenerator, _model_codes, extract
from aegisrag.retrieval.lexical import Corpus, Hit
from aegisrag.semantic import SourceQuoteSelector, _faithful_operators


class Completer:
    def __init__(self, output, choice=None):
        self.output = output
        self.choice = choice
        self.prompts = []

    def complete_source_choice(self, prompt):
        self.prompts.append(prompt)
        output = self.choice if self.choice is not None else self.output
        if isinstance(output, Exception):
            raise output
        return output

    def complete_source_translation(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def _hits(documents):
    return [Hit(chunk, 1.0, "fixture") for chunk in Corpus.build(documents).chunks]


def test_cross_language_choice_maps_only_prepared_original_sentence():
    documents = {
        "greenhouse.md": (
            "温室的月度通行证可在购买后21天内激活。\n"
            "温室的季度通行证可在购买后7天内激活。"
        )
    }
    hits = _hits(documents)
    completer = Completer(json.dumps({
        "S1": "The greenhouse monthly pass can be activated within 21 days after purchase.",
        "S2": "The greenhouse quarterly pass can be activated within 7 days after purchase.",
    }), "S1 [end of text]\r\n")
    selector = SourceQuoteSelector(completer)
    result = selector.answer(
        "How many days after purchase can I activate a monthly greenhouse pass?", hits
    )
    assert result.status == "answered"
    assert result.reason == "verified_semantic_quote"
    assert result.answer == "温室的月度通行证可在购买后21天内激活。"
    citation = result.citations[0]
    assert citation.claim == documents["greenhouse.md"][citation.start:citation.end]
    assert "How many days" not in completer.prompts[0]
    assert "月度通行证" in completer.prompts[0]


@pytest.mark.parametrize("output", ["S99", "S1 because", "S1\nS2", "S0", "S1 [end of text] extra"])
def test_malformed_or_out_of_range_choice_cannot_answer(output):
    hits = _hits({"greenhouse.md": "The monthly pass can be activated within 21 days."})
    result = SourceQuoteSelector(Completer(output)).answer("Monthly pass deadline?", hits)
    assert result.status == "abstained" and result.citations == ()


def test_none_and_local_failure_do_not_fall_back_to_related_source():
    hits = _hits({"greenhouse.md": "季度通行证可在购买后7天内激活。"})
    query = "How many days after purchase can I activate an annual greenhouse pass?"
    none = GroundedGenerator(SourceQuoteSelector(Completer(json.dumps({
        "S1": "The quarterly pass can be activated within 7 days after purchase."
    }), "NONE [end of text]")),
                             semantic_selection=True).answer(query, hits)
    assert none.status == "abstained" and none.citations == ()
    failure = GroundedGenerator(SourceQuoteSelector(Completer(OSError("model failed"))),
                                semantic_selection=True).answer(query, hits)
    assert failure.status == "error" and failure.citations == ()


def test_wrong_identifier_and_unknown_amount_are_rejected_after_model_choice():
    hits = _hits({"devices.md": "R4 探针校准周期为8个月。\nR5 探针校准周期为11个月。"})
    result = SourceQuoteSelector(Completer(json.dumps({
        "S1": "The R4 probe is calibrated every 8 months.",
        "S2": "The R5 probe is calibrated every 11 months.",
    }), "S2")).answer(
        "How often is the R5 probe calibrated?", hits
    )
    assert result.status == "answered" and "R5" in result.answer
    money = _hits({"greenhouse.md": "月度通行证可在购买后21天内激活。"})
    result = GroundedGenerator(SourceQuoteSelector(Completer(json.dumps({
        "S1": "The monthly pass can be activated within 21 days after purchase."
    }), "S1")),
                               semantic_selection=True).answer(
        "How much does the monthly pass cost?", money
    )
    assert result.status == "abstained" and result.citations == ()


def test_model_codes_are_detected_next_to_han_characters():
    assert _model_codes("K4温度探针每隔12个月校准一次。") == {"k4"}
    assert _model_codes("R5 探针") == {"r5"}


def test_restrictive_only_operator_is_preserved_across_translation():
    assert _faithful_operators("蓝色盒子仅可在室内存放。",
                              "The blue box may only be stored indoors.")
    assert not _faithful_operators("蓝色盒子可在室内存放。",
                                  "The blue box may only be stored indoors.")


def test_two_generation_semantic_result_survives_lexical_detail_gate():
    hits = _hits({"greenhouse.md": "温室的月度通行证可在购买后21天内激活。"})
    query = "How many days after purchase can I activate a monthly greenhouse pass?"
    assert extract(query, hits).status == "abstained"
    selected = GroundedGenerator(SourceQuoteSelector(Completer(json.dumps({
        "S1": "The greenhouse monthly pass can be activated within 21 days after purchase."
    }), "S1")),
                                 semantic_selection=True).answer(query, hits)
    assert selected.status == "answered" and selected.reason == "verified_semantic_quote"


def test_source_only_translation_rejects_a_different_object_and_detail():
    docs = {"workshop.md": "周末课程须在开课前6天改期。\n平日课程须在开课前2天改期。"}
    translations = json.dumps({"S1": "Weekend classes must be rescheduled 6 days before start.",
                               "S2": "Weekday classes must be rescheduled 2 days before start."})
    selector = SourceQuoteSelector(Completer(translations, "NONE"))
    assert selector.answer("How many days before start can I reschedule an evening class?",
                           _hits(docs)).status == "abstained"


def test_fenced_list_of_singleton_translations_is_parsed_without_question_leakage():
    docs = {"garden.md": "夜间花园票可在入园前48小时改签。\n白天花园票可在入园前24小时改签。"}
    output = (
        '```json\r\n[{"S1": "Night garden tickets can be changed 48 hours before entry."},'
        '{"S2": "Day garden tickets can be changed 24 hours before entry."}]'
        '\r\n``` [end of text]'
    )
    result = SourceQuoteSelector(Completer(output, "S1")).answer(
        "How many hours before entry can I change a night garden ticket?", _hits(docs)
    )
    assert result.status == "answered"
    assert result.answer == "夜间花园票可在入园前48小时改签。"


@pytest.mark.parametrize("output", [
    '{"S1": "The monthly pass takes 7 days."}',
    '{"S2": "The monthly pass takes 21 days."}',
    '{"S1": "The monthly pass takes 21 days.", "extra": "answer"}',
    '{"S1": "The monthly pass cannot be activated within 21 days."}',
])
def test_invalid_or_unfaithful_translation_cannot_support_an_answer(output):
    hits = _hits({"passes.md": "月度通行证可在购买后21天内激活。"})
    result = SourceQuoteSelector(Completer(output, "S1")).answer(
        "How many days after purchase can I activate a monthly pass?", hits
    )
    assert result.status == "abstained"
