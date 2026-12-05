from aegisrag.procedure_guide import procedure_source


def test_procedure_requires_a_unique_match_and_returns_the_exact_claim():
    text = ("amber|yellow+panel+stuck\tTurn the panel off and ask the operator to inspect it.\n"
            "panel+button+stuck\tDo not force the button.")
    quote = procedure_source("guide.txt", text, "The yellow panel is stuck.")
    assert quote.claim == "Turn the panel off and ask the operator to inspect it."
    assert text[quote.start:quote.end] == quote.claim
    assert procedure_source("guide.txt", text, "The yellow panel is stuck at the button.") is None
    assert procedure_source("guide.txt", text, "The yellow panel needs cleaning.") is None
