"""Current availability needs count evidence, not a nearby loan-duration sentence."""

from aegisrag.grounded import extract
from aegisrag.retrieval.lexical import Chunk, Hit


def _evidence():
    source = "折叠椅借阅登记后应在7天内归还。"
    return [Hit(Chunk("leaf", "chairs.md", "r1", 0, len(source), source), 1.0, "test")]


def test_current_available_item_count_abstains_from_duration_evidence():
    for question in ("今天还有多少把折叠椅可借？", "目前还剩几把折叠椅可借？"):
        result = extract(question, _evidence())
        assert (result.status, result.reason) == ("abstained", "no_live_inventory")


def test_documented_loan_duration_still_answers():
    result = extract("折叠椅借阅登记后几天内归还？", _evidence())
    assert result.status == "answered"
    assert result.citations[0].claim in _evidence()[0].chunk.text
