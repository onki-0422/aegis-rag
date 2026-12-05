from aegisrag.api import TurnInput, create_app
from aegisrag.contracts import AnswerResult
from aegisrag.conversation import ConversationService
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
from aegisrag.support import SupportChain


class MissingQuoteModel:
    def answer(self, _query, _hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def test_structured_faq_preserves_route_contract_and_exact_citation_without_socket():
    documents = {"support.md": (
        "# Returns\nQ1. What if my parcel arrives damaged?\n"
        "If damaged, contact support within 7 days and provide photos.\n"
    )}
    corpus = Corpus.build(documents)
    service = ConversationService(SupportChain(
        indexes={"lexical": EvidenceIndex(corpus, documents)},
        generator=GroundedGenerator(MissingQuoteModel()), k=4,
    ))

    app = create_app(service)
    route = next(route for route in app.routes if route.path == "/v1/chat/turn")
    body = route.endpoint(TurnInput(
        schema_version=1, session_id="faq",
        question="What should I do if my parcel arrives damaged?",
    ))
    assert body["schema_version"] == 1 and body["snapshot"] == corpus.snapshot
    assert body["status"] == "answered"
    assert "contact support within 7 days" in body["message"]
    assert all(
        source["claim"] == documents[source["document"]][source["start"]:source["end"]]
        for source in body["sources"]
    )
