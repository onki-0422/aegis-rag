"""New Phase 05 customer journeys, separate from the Phase 04 scoring sets."""

import pytest
from fastapi.testclient import TestClient

from aegisrag.api import create_app
from aegisrag.contracts import AnswerResult
from aegisrag.conversation import ConversationService
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.support import SupportChain

pytestmark = pytest.mark.loopback_socketpair

POLICY = (
    "# 星音耳机售后\n"
    "未拆封的星音耳机可在签收后 21 天内退货。\n"
    "耳机到货损坏时，4 天内联系客服并提供序列号照片。\n"
    "本资料不提供实时库存数量。\n"
)


class MissingQuoteModel:
    def answer(self, _query, _hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def test_supported_missing_detail_followup_isolation_and_absent_fact():
    documents = {"headphones.md": POLICY}
    corpus = Corpus.build(documents)
    service = ConversationService(
        SupportChain(
            indexes={"lexical": EvidenceIndex(corpus, documents)},
            generator=GroundedGenerator(MissingQuoteModel()),
            k=4,
        )
    )
    client = TestClient(create_app(service))

    def ask(session, question):
        response = client.post(
            "/v1/chat/turn",
            json={"schema_version": 1, "session_id": session, "question": question},
        )
        assert response.status_code == 200
        return response.json()

    def exact(response):
        assert response["snapshot"] == corpus.snapshot
        assert all(
            source["claim"] == POLICY[source["start"] : source["end"]]
            for source in response["sources"]
        )

    missing = ask("new", "它的退货期呢？")
    assert (missing["status"], missing["reason"], missing["generations"]) == (
        "abstained", "missing_context", 0,
    )

    answered = ask("buyer-a", "星音耳机未拆封后多久能退货？")
    assert answered["status"] == "answered" and "21 天内退货" in answered["message"]
    exact(answered)

    followup = ask("buyer-a", "它到货损坏怎么办？")
    assert followup["status"] == "answered"
    assert "4 天内联系客服" in followup["message"]
    assert "星音耳机" in followup["resolved_query"]
    exact(followup)

    isolated = ask("buyer-b", "它到货损坏怎么办？")
    assert (isolated["status"], isolated["reason"]) == ("abstained", "missing_context")
    assert isolated["sources"] == []

    absent = ask("buyer-a", "星音耳机现在还剩多少库存？")
    assert absent["status"] == "abstained" and absent["sources"] == []
