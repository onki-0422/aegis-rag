from aegisrag.contracts import AnswerResult
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus


class MissingQuoteModel:
    def answer(self, _query, _hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def test_evidence_index_keeps_exact_source_offsets_and_skips_secret_url():
    documents = {
        "help.md": (
            "# Delivery Help\n"
            "Source: https://example.org/help\n"
            "Tracking link: https://example.org/order?auth_token=private-value\n"
            "A returned parcel can be reshipped or refunded through support.\n"
        )
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    hits = index.search("returned parcel reshipped", 4)
    assert hits
    assert all("private-value" not in chunk.text for chunk in index.chunks)
    assert all(
        documents[hit.chunk.document][hit.chunk.start : hit.chunk.end] == hit.chunk.text
        for hit in hits
    )


def test_heading_and_article_context_recover_specific_instructions():
    documents = {
        "order-help.md": (
            "# Order Help\n"
            "Contact support if delivery is late.\n"
            "Contact support if tracking stops.\n"
            "Contact support if the parcel is missing.\n"
        ),
        "wrong-item.md": (
            "# Wrong Item Received\n"
            "2) Wrong or incorrect item:\n"
            "Send pictures of the wrong item's labels and include your order number.\n"
        ),
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    question = "I received the wrong item. What should I send to support?"
    hits = index.search(question, 4)
    reply = GroundedGenerator(MissingQuoteModel()).answer(question, hits)
    assert hits[0].chunk.document == "wrong-item.md"
    assert reply.status == "answered"
    assert "include your order number" in reply.answer
    assert all(
        documents[next(h.chunk.document for h in hits if h.chunk.id == citation.chunk_id)][
            citation.start : citation.end
        ] == citation.claim
        for citation in reply.citations
    )


def test_long_generic_article_does_not_crowd_out_coupon_rule():
    documents = {
        "discounts.md": (
            "# Discounts and promotions\n"
            + "Coupon details and seasonal promotion dates are shown at checkout.\n" * 12
        ),
        "coupon.md": (
            "# Coupon restrictions\n"
            "Stacking rules: A coupon cannot be combined with another promotion.\n"
        ),
        "returns.md": "# Returns\nA return is available within 30 days.\n",
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    question = "Can I combine a coupon with another promotion?"
    hits = index.search(question, 4)
    reply = GroundedGenerator(MissingQuoteModel()).answer(question, hits)
    assert any(hit.chunk.document == "coupon.md" for hit in hits)
    assert reply.status == "answered"
    assert "cannot be combined" in reply.answer


def test_status_table_keeps_label_status_and_limiting_note_together():
    documents = {
        "systems.md": (
            "# Supported operating systems\n"
            "Chrome OS Flex\n"
            "?? Not officially supported\n"
            "May work on some models, but has not been tested by the maker.\n"
        )
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    hits = index.search("Does the maker officially support Chrome OS Flex?", 4)
    assert any(
        "Chrome OS Flex\n?? Not officially supported\nMay work" in hit.chunk.text
        for hit in hits
    )
    assert all(
        documents[hit.chunk.document][hit.chunk.start : hit.chunk.end] == hit.chunk.text
        for hit in hits
    )


def test_official_support_answer_keeps_the_table_qualification():
    documents = {
        "systems.md": (
            "# Device operating systems\n"
            "Chrome OS Flex\n"
            "?? Not officially supported\n"
            "May work on some models, but has not been tested by the maker.\n"
            "\nChrome OS Flex may install on some devices, but:\n"
            "- The maker does not test or support Chrome OS Flex.\n"
        )
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    question = "Does the maker officially support Chrome OS Flex?"
    hits = index.search(question, 4)
    reply = GroundedGenerator(MissingQuoteModel()).answer(question, hits)
    assert hits[0].chunk.text.startswith("Chrome OS Flex\n?? Not officially supported")
    assert reply.status == "answered"
    assert "May work on some models" in reply.answer
    assert "Not officially supported" in reply.answer
    assert all(
        documents[hit.chunk.document][citation.start : citation.end] == citation.claim
        for citation in reply.citations
        for hit in hits if hit.chunk.id == citation.chunk_id
    )


def test_generic_compatibility_table_retrieves_its_status_and_qualification():
    documents = {
        "compatibility.md": (
            "# Runtime compatibility\n"
            "Runtime Z\n"
            "?? Compatibility is limited\n"
            "Behavior can vary by configuration; this has not been evaluated.\n"
        )
    }
    index = EvidenceIndex(Corpus.build(documents), documents)

    hits = index.search("Is Runtime Z compatibility confirmed?", 2)

    assert hits
    assert "Runtime Z\n?? Compatibility is limited" in hits[0].chunk.text
    assert "has not been evaluated" in hits[0].chunk.text


def test_faq_question_is_paired_with_its_answer_not_returned_as_answer():
    documents = {
        "memory.md": (
            "# Memory help\nQ2. Can batches use different memory brands?\n"
            "Yes, brands may differ between batches.\n"
        )
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    hits = index.search("Can batches use different memory brands?", 4)
    reply = GroundedGenerator(MissingQuoteModel()).answer(
        "Can batches use different memory brands?", hits
    )
    assert reply.status == "answered"
    assert "brands may differ" in reply.answer


def test_structured_faq_table_and_steps_keep_source_offsets():
    documents = {
        "policy.md": (
            "# Device support\n"
            "Q1. What if the parcel arrives damaged?\n"
            "If damaged, contact support within 7 days and provide photos.\n"
            "Chrome OS Flex\n"
            "?? Not officially supported\n"
            "May work on some models, but has not been tested.\n"
            "1) Photograph the serial label.\n"
            "2) Submit the order number.\n"
        )
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    records = index.records
    faq = next(record for record in records if record.record_type == "faq")
    table = next(record for record in records if record.record_type == "table")
    steps = [record for record in records if record.record_type == "step"]
    assert faq.question == "What if the parcel arrives damaged?"
    assert "contact support within 7 days" in faq.answer
    assert faq.conditions and faq.required_actions
    assert table.product_or_version == "Chrome OS Flex"
    assert "malformed_status_symbol" in table.review_flags
    assert {record.step_number for record in steps} == {1, 2}
    assert all(record.extraction_confidence is None for record in records)
    assert all(
        documents[record.document_id][record.source_span_start:record.source_span_end]
        == index.record(record.evidence_id).answer
        for record in records if record.record_type != "faq"
    )
    assert documents[faq.document_id][faq.source_span_start:faq.source_span_end].endswith(faq.answer)
    assert all(record.snapshot_hash == index.snapshot for record in records)
    assert index.adjacent_records(faq.evidence_id)


def test_structured_records_flag_duplicate_and_possible_conflict_without_policy_choice():
    documents = {
        "yes.md": "# Checkout\nQ1. Can a voucher be stacked?\nYes, a voucher can be stacked with a sale.\n",
        "no.md": "# Checkout\nQ1. Can a voucher be stacked?\nNo, a voucher cannot be stacked with a sale.\n",
        "repeat.md": "# Checkout\nQ2. Can a voucher be stacked?\nYes, a voucher can be stacked with a sale.\n",
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    faq = [record for record in index.records if record.record_type == "faq"]
    assert len(faq) == 3
    assert all("possible_conflict" in record.review_flags for record in faq)
    assert all(
        "duplicate_answer" in record.review_flags
        for record in faq if record.document_id in {"yes.md", "repeat.md"}
    )
    assert "duplicate_answer" not in next(
        record.review_flags for record in faq if record.document_id == "no.md"
    )


def test_secret_url_inside_paired_faq_answer_cannot_enter_index_or_records():
    documents = {
        "help.md": (
            "# Account help\n"
            "Q1. Where is the tracking link?\n"
            "Open https://example.org/orders?auth_token=private-value\n"
            "Q2. How do I contact support?\n"
            "Use the support form.\n"
        )
    }
    index = EvidenceIndex(Corpus.build(documents), documents)
    assert all(
        "private-value" not in chunk.text + chunk.context
        for chunk in index.chunks
    )
    assert all("private-value" not in record.answer for record in index.records)
    assert any(record.question == "How do I contact support?" for record in index.records)


def test_wrapped_faq_question_links_answer_across_blank_and_continuation_lines():
    documents = {"system.md": (
        "# System FAQ\n"
        " Q1. Does the device reactivate after installing\n"
        " Windows 11 Pro?\n"
        " \n\n"
        " Yes. The activation key is bound to the hardware.\n"
        " Reinstalling Windows 11 Pro will reactivate online.\n"
        " Q2. Is Office included?\n"
        " No. Office is not pre-installed.\n"
    )}
    index = EvidenceIndex(Corpus.build(documents), documents)
    first = next(record for record in index.records if record.question and "reactivate" in record.question)
    assert first.record_type == "faq"
    assert "installing\n Windows 11 Pro?" in first.question
    assert "activation key is bound to the hardware" in first.answer
    assert "Reinstalling Windows 11 Pro will reactivate online" in first.answer
    assert "Is Office included?" not in first.answer
    original = documents[first.document_id][first.source_span_start:first.source_span_end]
    assert original.startswith("Q1.") and original.endswith("online.")
    assert first.source_span_end > next(
        chunk.end for chunk in index.chunks if chunk.id == first.evidence_id
    )


def test_wrapped_faq_expansion_refuses_later_secret_url():
    documents = {"help.md": (
        "# Help\nQ1. How do I track an order?\n"
        "Use the account page.\n"
        "Debug link: https://example.org/orders?auth_token=private-value\n"
        "Q2. How do I contact support?\nUse the support form.\n"
    )}
    index = EvidenceIndex(Corpus.build(documents), documents)
    assert all("private-value" not in record.answer for record in index.records)
    tracking = next(record for record in index.records if record.question and "track" in record.question)
    assert "secret_in_faq_block" in tracking.review_flags
