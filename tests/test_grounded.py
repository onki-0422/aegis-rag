from pathlib import Path

import pytest

from aegisrag.contracts import AnswerResult, Citation
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import (
    Corpus,
    Hit,
    LexicalIndex,
    policy_tokens,
    read_documents,
)

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "examples/synthetic-shop/policies"


def test_exact_but_unrelated_model_quote_cannot_supply_an_undocumented_detail():
    documents = {"lamp.md": "# Reading lamp\nReading lamp warranty lasts for 9 months.\n"}
    hits = EvidenceIndex(Corpus.build(documents), documents).search(
        "What is the reading lamp repair center street address?", 4,
    )

    class UnrelatedModel:
        def answer(self, _query, model_hits):
            chunk = model_hits[0].chunk
            citation = Citation(chunk.text, chunk.id, chunk.start, chunk.end)
            return AnswerResult(1, "answered", chunk.text, (citation,), "verified_model_quote")

    result = GroundedGenerator(UnrelatedModel()).answer(
        "What is the reading lamp repair center street address?", hits,
    )
    assert result.status == "abstained" and result.citations == ()


@pytest.fixture
def index():
    return LexicalIndex(Corpus.build(read_documents(POLICIES)), tokenize=policy_tokens)


class AbstainingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


@pytest.mark.parametrize(
    ("question", "expected", "documents"),
    [
        ("L2 阅读灯的盒子里有没有充电头？", ("不含充电头",), {"products.md"}),
        ("现货付款后多久会交给快递？", ("2 个工作日",), {"delivery.md"}),
        ("我能在收到商品时再付款吗？", ("不支持货到付款",), {"purchase.md"}),
        ("完整没拆封的商品签收满十四天还可以申请退货吗？", ("第 14 天",), {"returns.md"}),
        ("退件验收通过以后，多久会开始把钱退回原渠道？", ("5 个工作日",), {"refunds.md"}),
        (
            "澄光阅读灯 L2 属于哪些商品？；追问：它的保修期呢？",
            ("12 个月",),
            {"warranty.md"},
        ),
        (
            "买一包晨纸画纸 S4，包装有几张？不足 199 元的基础运费是多少？",
            ("30 张", "12 元"),
            {"products.md", "purchase.md"},
        ),
    ],
)
def test_source_quoted_fallback_covers_development_questions(
    index, question, expected, documents
):
    result = GroundedGenerator(AbstainingModel()).answer(
        question, index.search(question, 4)
    )
    assert result.status == "answered"
    assert all(item in result.answer for item in expected)
    chunks = {chunk.id: chunk for chunk in index.chunks}
    assert {chunks[c.chunk_id].document for c in result.citations} == documents
    assert all(
        chunks[c.chunk_id].text[c.start - chunks[c.chunk_id].start : c.end - chunks[c.chunk_id].start]
        == c.claim
        for c in result.citations
    )


def test_gap_and_model_error_do_not_become_answers(index):
    query = "退货仓库在哪条街道？"
    hits = index.search(query, 4)
    missing = GroundedGenerator(AbstainingModel()).answer(query, hits)
    assert missing.status == "abstained"

    class FailedModel:
        def answer(self, query, hits):
            return AnswerResult(1, "error", None, (), "provider_timeout")

    failed = GroundedGenerator(FailedModel()).answer(query, hits)
    assert (failed.status, failed.reason) == ("error", "provider_timeout")

    supported = GroundedGenerator(FailedModel()).answer(
        "现货付款后多久会交给快递？",
        index.search("现货付款后多久会交给快递？", 4),
    )
    assert supported.status == "answered"
    assert supported.reason == "extractive_after_model_error"


def test_incomplete_model_quote_yields_multi_source_reply(index):
    query = "买一包晨纸画纸 S4，包装有几张？不足 199 元的基础运费是多少？"
    hits = index.search(query, 4)

    class ShallowModel:
        def answer(self, query, hits):
            chunk = hits[0].chunk
            claim = "晨纸画纸 S4"
            start = chunk.text.index(claim)
            return AnswerResult(
                1,
                "answered",
                claim,
                (Citation(claim, chunk.id, chunk.start + start, chunk.start + start + len(claim)),),
                "verified_model_quote",
            )

    reply = GroundedGenerator(ShallowModel()).answer(query, hits)
    assert reply.reason == "extractive_fallback"
    assert "30 张" in reply.answer and "12 元" in reply.answer
    assert len(reply.citations) == 2


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("现在 P8 还剩多少盒库存？", None),
        ("订单已经进入发货处理，还能直接取消并两天退款吗？", "退货政策"),
        ("L2 灯被我摔坏又进水，十二个月内算保修吗？", "不在保修范围"),
        ("阅读灯电气故障报修要交什么？", "订单编号"),
    ],
)
def test_exposed_customer_risks_require_matching_policy_condition(
    index, question, expected
):
    reply = GroundedGenerator(AbstainingModel()).answer(
        question, index.search(question, 4)
    )
    if expected is None:
        assert reply.status == "abstained"
    else:
        assert reply.status == "answered"
        assert expected in reply.answer


def test_english_return_deadline_keeps_delivery_condition():
    text = (
        "Example Devices provides a 30-day return policy. "
        "You can request a return within 30 days of the delivery date."
    )
    index = LexicalIndex(Corpus.build({"returns.md": text}), tokenize=policy_tokens)
    question = "When can I request a return after delivery?"
    hits = index.search(question, 1)

    class ShortModel:
        def answer(self, _query, model_hits):
            chunk = model_hits[0].chunk
            claim = "30 days"
            start = chunk.text.index(claim)
            return AnswerResult(
                1, "answered", claim,
                (Citation(claim, chunk.id, start, start + len(claim)),),
                "verified_model_quote",
            )

    reply = GroundedGenerator(ShortModel()).answer(question, hits)
    assert "within 30 days of the delivery date" in reply.answer


def test_short_deadline_quote_keeps_required_contact_action():
    text = "If an item arrives damaged, please contact customer support within 7 days."
    index = LexicalIndex(Corpus.build({"damaged.md": text}), tokenize=policy_tokens)

    class ShortDeadlineModel:
        def answer(self, _query, model_hits):
            chunk = model_hits[0].chunk
            claim = "7 days"
            start = chunk.text.index(claim)
            return AnswerResult(
                1, "answered", claim,
                (Citation(claim, chunk.id, chunk.start + start, chunk.start + start + len(claim)),),
                "verified_model_quote",
            )

    reply = GroundedGenerator(ShortDeadlineModel()).answer(
        "When should I contact support if an item arrives damaged?",
        index.search("When should I contact support if an item arrives damaged?", 1),
    )
    assert "contact customer support within 7 days" in reply.answer


def test_shipped_address_policy_beats_generic_address_intro():
    text = (
        "Changing your shipping address after placing an order may be possible "
        "depending on your order status.\n"
        "Once shipped, address changes cannot be guaranteed."
    )
    index = LexicalIndex(Corpus.build({"address.md": text}), tokenize=policy_tokens)
    question = "Can I change my shipping address after the order ships?"
    reply = GroundedGenerator(AbstainingModel()).answer(question, index.search(question, 1))
    assert "Once shipped, address changes cannot be guaranteed" in reply.answer


def test_explicit_model_code_excludes_evidence_for_another_model():
    corpus = Corpus.build({
        "alpha.md": "R9 optical sensor warranty period is 6 months.",
        "beta.md": "Q7 optical sensor warranty period is 12 months.",
    })
    hits = [
        Hit(chunk, 10.0 if chunk.document == "alpha.md" else 1.0, "synthetic")
        for chunk in corpus.chunks
    ]
    question = "For the Q7 optical sensor, what is the warranty period?"
    reply = GroundedGenerator(AbstainingModel()).answer(question, hits)
    assert reply.status == "answered"
    assert reply.answer == "Q7 optical sensor warranty period is 12 months."
    assert reply.citations[0].chunk_id == corpus.chunks[1].id


def test_explicit_model_code_abstains_when_only_another_model_is_documented():
    corpus = Corpus.build({"alpha.md": "R9 optical sensor warranty period is 6 months."})
    hits = [Hit(corpus.chunks[0], 1.0, "synthetic")]
    reply = GroundedGenerator(AbstainingModel()).answer(
        "For the Q7 optical sensor, what is the warranty period?", hits,
    )
    assert (reply.status, reply.reason) == ("abstained", "no_supported_sentence")


def test_exact_quote_for_another_model_does_not_override_model_code_boundary():
    text = "R9 optical sensor warranty period is 6 months."
    corpus = Corpus.build({"alpha.md": text})
    hits = [Hit(corpus.chunks[0], 1.0, "synthetic")]

    class WrongModel:
        def answer(self, _query, model_hits):
            chunk = model_hits[0].chunk
            citation = Citation(text, chunk.id, chunk.start, chunk.end)
            return AnswerResult(1, "answered", text, (citation,), "verified_model_quote")

    reply = GroundedGenerator(WrongModel()).answer(
        "For the Q7 optical sensor, what is the warranty period?", hits,
    )
    assert reply.status == "abstained"


def test_second_source_sentence_cannot_introduce_another_model():
    corpus = Corpus.build({
        "alpha.md": "Q7 光学传感器保修期为12个月。",
        "beta.md": "R9 光学传感器校准周期为6个月。",
    })
    hits = [Hit(chunk, 1.0, "synthetic") for chunk in corpus.chunks]
    question = "Q7 光学传感器的保修和校准周期分别多久？"
    reply = GroundedGenerator(AbstainingModel()).answer(question, hits)
    assert reply.status == "answered"
    assert "Q7 光学传感器保修期为12个月。" in reply.answer
    assert "R9" not in reply.answer


def test_fallback_selection_is_stable_when_retrieval_scores_are_rescaled():
    corpus = Corpus.build({
        "overview.md": "Thermostat reset overview.",
        "procedure.md": (
            "To reset the thermostat after a power outage, "
            "hold the center button for ten seconds."
        ),
    })
    chunks = {chunk.document: chunk for chunk in corpus.chunks}
    question = "How do I reset the thermostat after a power outage?"

    def answer(overview_score, procedure_score):
        hits = [
            Hit(chunks["overview.md"], overview_score, "synthetic"),
            Hit(chunks["procedure.md"], procedure_score, "synthetic"),
        ]
        return GroundedGenerator(AbstainingModel()).answer(question, hits)

    low = answer(0.5, 0.4)
    high = answer(50.0, 40.0)
    assert low.status == high.status == "answered"
    assert low.answer == high.answer == chunks["procedure.md"].text
    assert low.citations == high.citations


def test_where_to_check_selects_location_instruction_over_scenario():
    text = (
        "Scenario 1: The device turns on normally.\n"
        "Recommended: Check in the BIOS Menu.\n"
    )
    index = LexicalIndex(Corpus.build({"specs.md": text}), tokenize=policy_tokens)
    query = "Where can I check the device specifications?"
    reply = GroundedGenerator(AbstainingModel()).answer(query, index.search(query, 1))
    assert "Check in the BIOS Menu" in reply.answer


def test_relevant_exact_model_quote_survives_bad_lexical_fallback():
    text = (
        "Need to confirm your device's exact specs? "
        "Beyond your online order, you can verify it physically.\n"
        "Recommended: Check in the BIOS Menu"
    )
    index = LexicalIndex(Corpus.build({"specs.md": text}), tokenize=policy_tokens)
    question = "Where can I check my device's exact specifications?"

    class BIOSModel:
        def answer(self, _query, model_hits):
            chunk = model_hits[0].chunk
            claim = "Check in the BIOS Menu"
            start = chunk.text.index(claim)
            return AnswerResult(
                1, "answered", claim,
                (Citation(claim, chunk.id, start, start + len(claim)),),
                "verified_model_quote",
            )

    reply = GroundedGenerator(BIOSModel()).answer(question, index.search(question, 1))
    assert reply.answer == "Check in the BIOS Menu"


def test_short_non_quantitative_quote_uses_complete_source_instruction():
    text = (
        "# Wrong Item\n"
        "Send wrong item photos showing labels and include your order number."
    )
    index = LexicalIndex(Corpus.build({"wrong.md": text}), tokenize=policy_tokens)
    question = "What should I send after receiving the wrong item?"

    class TruncatedModel:
        def answer(self, _query, model_hits):
            chunk = model_hits[0].chunk
            claim = "Send wrong item photos showing labels"
            start = chunk.text.index(claim)
            return AnswerResult(
                1, "answered", claim,
                (Citation(claim, chunk.id, start, start + len(claim)),),
                "verified_model_quote",
            )

    reply = GroundedGenerator(TruncatedModel()).answer(question, index.search(question, 1))
    assert "include your order number" in reply.answer


def test_documented_gap_and_live_stock_cannot_be_overridden_by_exact_model_quote():
    class ExactModel:
        def __init__(self, quote):
            self.quote = quote

        def answer(self, _query, hits):
            chunk = hits[0].chunk
            start = chunk.text.index(self.quote)
            citation = Citation(
                self.quote, chunk.id, chunk.start + start,
                chunk.start + start + len(self.quote),
            )
            return AnswerResult(1, "answered", self.quote, (citation,), "verified_model_quote")

    gap_text = "本资料不提供退货仓库详细地址。请联系客服申请退货并获取进一步说明。"
    gap_index = LexicalIndex(Corpus.build({"returns.md": gap_text}), tokenize=policy_tokens)
    question = "退货仓库地址在哪里？"
    gap = GroundedGenerator(ExactModel("请联系客服申请退货并获取进一步说明。"))
    result = gap.answer(question, gap_index.search(question, 1))
    assert (result.status, result.reason) == ("abstained", "documented_policy_gap")

    stock_text = "The catalog badge says In Stock, but it has no live inventory count."
    stock_index = LexicalIndex(Corpus.build({"catalog.md": stock_text}), tokenize=policy_tokens)
    question = "How many units are in stock right now?"
    stock = GroundedGenerator(ExactModel("The catalog badge says In Stock"))
    result = stock.answer(question, stock_index.search(question, 1))
    assert (result.status, result.reason) == ("abstained", "no_live_inventory")
