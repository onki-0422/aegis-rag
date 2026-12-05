"""Safety boundary of the isolated translation/support research runner."""

import json

from aegisrag.semantic_support import check_translated_source


class FakeCompleter:
    def __init__(self, translation: str, choice: str = "SUPPORTED"):
        self.translation = translation
        self.choice = choice
        self.prompts: list[tuple[str, str]] = []

    def complete_source_translation(self, prompt: str) -> str:
        self.prompts.append(("translation", prompt))
        return self.translation

    def complete_source_choice(self, prompt: str) -> str:
        self.prompts.append(("choice", prompt))
        return self.choice


def _case() -> dict:
    quote = "K6传感器仅可用软刷清理。"
    return {"id": "synthetic", "tag": "identifier_positive", "source": "设备说明\n" + quote,
            "candidate": quote, "query": "How should the K6 sensor be cleaned?",
            "expected_supported": True}


def test_source_only_translation_precedes_current_question_check():
    completer = FakeCompleter(json.dumps({"S1": "The K6 sensor may only be cleaned with a soft brush."}),
                              "SUPPORTED [end of text]")
    result = check_translated_source(_case(), completer)
    assert result["passed"] and result["model_calls"] == 2
    assert result["source_start"] == len("设备说明\n")
    assert [kind for kind, _ in completer.prompts] == ["translation", "choice"]
    assert _case()["query"] not in completer.prompts[0][1]
    assert _case()["query"] in completer.prompts[1][1]
    assert _case()["candidate"] in completer.prompts[1][1]


def test_identifier_change_in_translation_stops_before_verifier():
    completer = FakeCompleter(json.dumps({"S1": "The K7 sensor may only be cleaned with a soft brush."}))
    result = check_translated_source(_case(), completer)
    assert result["reason"] == "translation_invalid_or_unfaithful"
    assert result["model_calls"] == 1 and not result["passed"]
    assert [kind for kind, _ in completer.prompts] == ["translation"]


def test_untranslated_han_and_nonfinite_verdict_fail_closed():
    untranslated = FakeCompleter(json.dumps({"S1": "K6传感器仅可用软刷清理。"}))
    assert check_translated_source(_case(), untranslated)["reason"] == "translation_invalid_or_unfaithful"
    invalid = FakeCompleter(json.dumps({"S1": "The K6 sensor may only be cleaned with a soft brush."}),
                            "SUPPORTED because it mentions K6")
    result = check_translated_source(_case(), invalid)
    assert result["reason"] == "verdict_invalid" and not result["passed"]


def test_single_candidate_labelled_english_line_maps_to_same_source():
    line = "S1: The K6 sensor may only be cleaned with a soft brush. [end of text]"
    result = check_translated_source(_case(), FakeCompleter(line))
    assert result["passed"] and result["verdict"] == "SUPPORTED"
    assert result["translation"] == "The K6 sensor may only be cleaned with a soft brush."


def test_single_candidate_json_string_label_maps_to_same_source():
    source = "N4测距仪仅可用干布擦拭。"
    case = {"id": "format", "tag": "neutral", "source": "仪器\n" + source,
            "candidate": source, "query": "How should the N4 rangefinder be wiped?",
            "expected_supported": True}
    output = json.dumps("S1: The N4 rangefinder may only be wiped with a dry cloth.")
    result = check_translated_source(case, FakeCompleter(output + " [end of text]"))
    assert result["passed"] and result["verdict"] == "SUPPORTED"
    assert result["source_start"] == len("仪器\n")


def test_wrong_or_multiple_line_labels_cannot_translate():
    for line in ("S2: The K6 sensor may only be cleaned with a soft brush.",
                 "S1: The K6 sensor may only be cleaned.\nS2: Extra sentence.",
                 json.dumps("S2: The K6 sensor may only be cleaned."),
                 json.dumps("S1: The K6 sensor may only be cleaned.\nS2: Extra sentence.")):
        result = check_translated_source(_case(), FakeCompleter(line))
        assert result["reason"] == "translation_invalid_or_unfaithful"
