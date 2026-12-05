import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aegisrag.contracts import Budget, QueryRequest
from aegisrag.retrieval.lexical import Corpus, LexicalIndex, policy_tokens
from aegisrag.support import SupportChain


@pytest.fixture
def corpus():
    return Corpus.build({"returns.md": "未拆封画笔签收后18天内可申请退货。"})


def request(corpus, query="画笔退货期限", budget=None):
    budget = budget or Budget(2, 1, 1)
    return QueryRequest(1, "turn", query, "conventional", corpus.snapshot, "local", budget)


def chat_with_quote(messages):
    data = json.loads(messages[1].content)
    evidence = data["evidence"][0]
    claim = "18天"
    offset = evidence["text"].index(claim)
    return AIMessage(
        content=json.dumps(
            {
                "schema_version": 1,
                "status": "answered",
                "answer": claim,
                "citations": [
                    {
                        "claim": claim,
                        "chunk_id": evidence["chunk_id"],
                        "start": evidence["start"] + offset,
                        "end": evidence["start"] + offset + len(claim),
                    }
                ],
                "reason": "policy_quote",
            }
        )
    )


def test_langchain_chain_returns_verified_passage(corpus):
    chain = SupportChain(
        indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
        chat=RunnableLambda(chat_with_quote),
    )
    response = chain.invoke(request(corpus))
    assert response.result.status == "answered"
    assert response.message == "18天"
    assert (response.retrieval_passes, response.generations) == (1, 1)
    (source,) = response.sources
    assert source.document == "returns.md"
    assert source.passage[source.start : source.end] == source.claim == "18天"


def test_no_evidence_and_exhausted_budget_never_invoke_chat(corpus):
    def never(_messages):
        pytest.fail("generator should not run")

    chain = SupportChain(
        indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
        chat=RunnableLambda(never),
    )
    missing = chain.invoke(request(corpus, "街道地址"))
    limited = chain.invoke(request(corpus, budget=Budget(1, 1, 1)))
    assert (missing.result.reason, limited.result.reason) == (
        "no_evidence",
        "generation_budget",
    )
    assert missing.sources == limited.sources == ()


def test_timeout_and_false_quote_are_typed_errors(corpus):
    def timeout(_messages):
        raise TimeoutError("offline timeout")

    timed = SupportChain(
        indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
        chat=RunnableLambda(timeout),
    ).invoke(request(corpus))
    assert timed.result.status == "error"
    assert timed.result.reason == "provider_timeout"
    assert timed.sources == ()

    def failure(_messages):
        raise ConnectionError("offline provider failure")

    failed = SupportChain(
        indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
        chat=RunnableLambda(failure),
    ).invoke(request(corpus))
    assert (failed.result.status, failed.result.reason) == ("error", "provider_failed")

    def false_quote(messages):
        data = json.loads(chat_with_quote(messages).content)
        data["citations"][0]["start"] -= 1
        data["citations"][0]["end"] -= 1
        return AIMessage(content=json.dumps(data))

    invalid = SupportChain(
        indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
        chat=RunnableLambda(false_quote),
    ).invoke(request(corpus))
    assert invalid.result.status == "error"
    assert invalid.result.reason == "invalid_provider_data"
    assert invalid.sources == ()
