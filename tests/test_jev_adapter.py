import pytest

from aegisrag.baseline import ExtractiveGenerator
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.providers.mock_jev import MockJevClient, MockJevStep
from aegisrag.retrieval.lexical import Corpus, LexicalIndex, policy_tokens
from aegisrag.support import SupportChain

JevEvidenceGate = pytest.importorskip(
    "aegisrag.adapters.jev", exc_type=ModuleNotFoundError
).JevEvidenceGate


def setup(probability=None, error=None, *, budget=None):
    budget = budget if budget is not None else Budget(2, 1, 1)
    corpus = Corpus.build({"returns.md": "画笔签收后14天内可退货。"})
    client = MockJevClient([MockJevStep(probability=probability, error=error)])
    gate = JevEvidenceGate(client_factory=lambda: client)
    chain = SupportChain(
        indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
        generator=ExtractiveGenerator(),
        gate=gate,
    )
    request = QueryRequest(
        1, "jev-mock", "画笔", "conventional", corpus.snapshot, "test", budget
    )
    return chain, client, request


def test_mock_jev_allows_and_records_exact_payload_and_usage():
    chain, client, request = setup(0.9)
    response = chain.invoke(request)
    assert response.result.status == "answered"
    assert response.generations == 1
    assert response.gate.outcome == "allow"
    assert (response.gate.input_tokens, response.gate.output_tokens) == (100, 1)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "jev-1.14.0"
    assert call["retry"].max_retries == 0
    assert call["state"]["customer_question"] == request.query
    assert call["state"]["retrieved_passages"][0]["document"] == "returns.md"
    assert call["questions"]["answerable"].type == "noul"


def test_mock_jev_denies_or_marks_uncertainty_without_generation():
    for probability, reason in (
        (0.1, "jev_evidence_insufficient"),
        (0.5, "jev_evidence_uncertain"),
    ):
        chain, client, request = setup(probability)
        response = chain.invoke(request)
        assert response.result.status == "abstained"
        assert response.result.reason == reason
        assert response.generations == 0
        assert response.sources == ()
        assert len(client.calls) == 1


def test_mock_jev_timeout_and_invalid_response_fall_back_to_a():
    for probability, error_type in (
        (None, "TimeoutError"),
        (float("nan"), "ValueError"),
    ):
        error = TimeoutError("mock timeout") if error_type == "TimeoutError" else None
        chain, client, request = setup(probability, error)
        response = chain.invoke(request)
        assert response.result.status == "answered"
        assert response.generations == 1
        assert response.gate.outcome == "fallback"
        assert response.gate.error_type == error_type
        assert len(client.calls) == 1


def test_budget_exhaustion_skips_mock_jev():
    chain, client, request = setup(0.9, budget=Budget(1, 1, 1))
    response = chain.invoke(request)
    assert response.result.reason == "generation_budget"
    assert response.gate is None
    assert client.calls == []


def test_jev_payload_masks_contact_details_before_transmission():
    corpus = Corpus.build({
        "support.md": (
            "Write to help@example.com or call +1 555 123 4567. "
            "See https://example.com/help?auth_token=private-value for details."
        )
    })
    hits = LexicalIndex(corpus, tokenize=policy_tokens).search("help", 1)
    payload = JevEvidenceGate().payload("My email is buyer@example.com", hits)
    assert "buyer@example.com" not in str(payload["state"])
    assert "help@example.com" not in str(payload["state"])
    assert "+1 555 123 4567" not in str(payload["state"])
    assert "private-value" not in str(payload["state"])
    assert payload["state"]["customer_question"] == "My email is [email redacted]"
