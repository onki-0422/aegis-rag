import pytest

from aegisrag.contracts import AnswerResult, Citation
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.verification import VerifyingGenerator


class QuotedModel:
    def __init__(self, quote, document=None):
        self.quote = quote
        self.document = document

    def answer(self, _query, hits):
        hit = next(
            hit for hit in hits
            if self.quote in hit.chunk.text
            and (self.document is None or hit.chunk.document == self.document)
        )
        start = hit.chunk.text.index(self.quote) + hit.chunk.start
        return AnswerResult(
            1, "answered", self.quote,
            (Citation(self.quote, hit.chunk.id, start, start + len(self.quote)),),
            "verified_model_quote",
        )


def hits(documents, query, k=4):
    index = EvidenceIndex(Corpus.build(documents), documents)
    return index.search(query, k)


@pytest.mark.parametrize(
    ("query", "source", "short_quote", "expected"),
    [
        ("When should I contact support if an item arrives damaged?",
         "If damaged, contact support within 7 days and provide photos.",
         "7 days", "contact support within 7 days"),
        ("Does the warranty cover water damage?",
         "The warranty does not cover water damage.",
         "cover water damage", "does not cover water damage"),
        ("Can I return an opened item?",
         "Returns are allowed unless the item is opened.",
         "Returns are allowed", "unless the item is opened"),
    ],
)
def test_short_exact_quote_is_corrected_to_complete_source_condition(
    query, source, short_quote, expected
):
    evidence = hits({"policy.md": "# Policy\n" + source + "\n"}, query)
    verifier = VerifyingGenerator(QuotedModel(short_quote))
    result = verifier.answer(query, evidence)
    assert result.status == "answered"
    assert expected in result.answer
    assert result.reason == "verified_source_correction"
    assert verifier.last_trace.correction_attempted


def test_wrong_product_and_shipped_delivery_confusion_abstain():
    product = hits({"a5.md": "# A5 Pro\nA5 Pro warranty covers battery failures.\n"},
                   "Does B7 Pro warranty cover battery failures?")
    wrong = VerifyingGenerator(QuotedModel("A5 Pro warranty covers battery failures."))
    result = wrong.answer("Does B7 Pro warranty cover battery failures?", product)
    assert result.status == "abstained"
    assert any(d.reason == "wrong_or_missing_product" for d in wrong.last_trace.decisions)

    delivery = hits({"delivery.md": "# Delivery\nAfter delivery, the address cannot be changed.\n"},
                    "Can I change my address after the order ships?")
    confused = VerifyingGenerator(QuotedModel("After delivery, the address cannot be changed."))
    result = confused.answer("Can I change my address after the order ships?", delivery)
    assert result.status == "abstained"
    assert any(d.reason == "shipping_delivery_mismatch" for d in confused.last_trace.decisions)


def test_documented_stock_gap_and_conflicting_policies_abstain():
    stock = hits({
        "inventory.md": "# Inventory\n本资料不提供实时库存数量。\n",
        "catalog.md": "# Catalog\nThe A5 Pro is available in black.\n",
    }, "A5 Pro 现在还有多少库存？")
    model = QuotedModel("The A5 Pro is available in black.")
    verifier = VerifyingGenerator(model)
    result = verifier.answer("A5 Pro 现在还有多少库存？", stock)
    assert (result.status, result.reason) == ("abstained", "documented_policy_gap")

    conflict = hits({
        "yes.md": "# Coupon stacking\nA coupon can be combined with a sale promotion.\n",
        "no.md": "# Coupon stacking\nA coupon cannot be combined with a sale promotion.\n",
    }, "Can a coupon be combined with a sale promotion?")
    verifier = VerifyingGenerator(QuotedModel("A coupon can be combined with a sale promotion."))
    result = verifier.answer("Can a coupon be combined with a sale promotion?", conflict)
    assert (result.status, result.reason) == ("abstained", "conflicting_evidence")
    assert not verifier.last_trace.correction_attempted


def test_complete_supported_quote_passes_without_correction():
    query = "What should I do if an item arrives damaged?"
    quote = "If damaged, contact support within 7 days and provide photos."
    verifier = VerifyingGenerator(QuotedModel(quote))
    result = verifier.answer(query, hits({"policy.md": "# Damaged items\n" + quote + "\n"}, query))
    assert result.status == "answered" and result.answer == quote
    assert not verifier.last_trace.correction_attempted


def test_chinese_han_pair_topic_match_does_not_false_abstain():
    query = "L2 阅读灯的盒子里有没有充电头？"
    quote = "澄光阅读灯 L2 含灯体和 USB-C 线，不含充电头。"
    verifier = VerifyingGenerator(QuotedModel(quote))
    result = verifier.answer(query, hits({"products.md": "# 阅读灯\n" + quote + "\n"}, query))
    assert result.status == "answered"
    assert result.answer == quote


def test_opposite_rules_for_before_and_after_shipping_are_not_a_conflict():
    documents = {
        "before.md": "# Address changes\nBefore shipment, an address change can be requested.\n",
        "after.md": "# Address changes\nOnce shipped, address changes cannot be guaranteed.\n",
    }
    query = "Can my address be changed after the order ships?"
    verifier = VerifyingGenerator(QuotedModel(
        "Once shipped, address changes cannot be guaranteed.", "after.md"
    ))
    result = verifier.answer(query, hits(documents, query))
    assert result.status == "answered"
    assert result.reason != "conflicting_evidence"


def test_multiple_sentences_do_not_borrow_negation_or_exception_from_neighbors():
    query = "Can I change my address after the order ships?"
    quote = (
        "Once shipped, address changes cannot be guaranteed. "
        "You may need to contact the carrier directly."
    )
    verifier = VerifyingGenerator(QuotedModel(quote))
    result = verifier.answer(query, hits({"address.md": "# Shipping\n" + quote + "\n"}, query))
    assert result.status == "answered"
    assert not verifier.last_trace.correction_attempted

    query = "Can components differ across batches?"
    quote = (
        "Yes, they may differ. Parts do not always use identical models. "
        "However, performance remains similar."
    )
    verifier = VerifyingGenerator(QuotedModel(quote))
    result = verifier.answer(query, hits({"components.md": "# Component batches\n" + quote + "\n"}, query))
    assert result.status == "answered"
    assert not verifier.last_trace.correction_attempted
