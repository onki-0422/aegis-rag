import json

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aegisrag.conversation import ConversationService
from aegisrag.retrieval.lexical import Corpus, LexicalIndex, policy_tokens
from aegisrag.support import SupportChain


def test_interleaved_sessions_and_followup_use_fresh_policy_evidence():
    corpus = Corpus.build(
        {
            "lamps.md": "阅读灯保修期是9个月。",
            "brushes.md": "未拆封画笔签收后18天内可退货。",
        }
    )
    prompts = []

    def chat(messages):
        payload = json.loads(messages[1].content)
        prompts.append(payload)
        query = payload["query"]
        if "街道地址" in query:
            return AIMessage(
                content=json.dumps(
                    {
                        "schema_version": 1,
                        "status": "abstained",
                        "answer": None,
                        "citations": [],
                        "reason": "not_in_policy",
                    }
                )
            )
        phrase = "9个月" if "阅读灯" in query else "18天"
        doc = next(item for item in payload["evidence"] if phrase in item["text"])
        start = doc["start"] + doc["text"].index(phrase)
        return AIMessage(
            content=json.dumps(
                {
                    "schema_version": 1,
                    "status": "answered",
                    "answer": phrase,
                    "citations": [
                        {
                            "claim": phrase,
                            "chunk_id": doc["chunk_id"],
                            "start": start,
                            "end": start + len(phrase),
                        }
                    ],
                    "reason": "source_quote",
                }
            )
        )

    service = ConversationService(
        SupportChain(
            indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
            chat=RunnableLambda(chat),
        )
    )
    lamp = service.turn("a", "阅读灯保修期是多久？")
    brush = service.turn("b", "未拆封画笔退货期限是多少？")
    lamp_followup = service.turn("a", "那它的保修期呢？")
    brush_followup = service.turn("b", "它的退货期限呢？")
    assert [turn.response.message for turn in (lamp, brush, lamp_followup, brush_followup)] == [
        "9个月",
        "18天",
        "9个月",
        "18天",
    ]
    assert [turn.response.sources[0].document for turn in service.history("a")] == [
        "lamps.md",
        "lamps.md",
    ]
    assert [turn.response.sources[0].document for turn in service.history("b")] == [
        "brushes.md",
        "brushes.md",
    ]
    assert "阅读灯" in lamp_followup.resolved_query
    assert "画笔" in brush_followup.resolved_query
    assert "画笔" not in lamp_followup.resolved_query
    assert "阅读灯" not in brush_followup.resolved_query

    absent = service.turn("a", "它的街道地址是什么？")
    assert absent.response.result.status == "abstained"
    assert absent.response.sources == ()
    assert "9个月" not in prompts[-1]["query"]
    assert all("9个月" not in item["text"] or item["document"] == "lamps.md" for item in prompts[-1]["evidence"])
    service.reset("a")
    reset_followup = service.turn("a", "它的保修期呢？")
    assert reset_followup.response.result.reason == "missing_context"
    assert service.history("b") == (brush, brush_followup)


def test_fresh_session_clarifies_and_reset_clears_context():
    corpus = Corpus.build({"lamps.md": "阅读灯保修期是9个月。"})

    def never(_messages):
        raise AssertionError("no model call expected")

    service = ConversationService(
        SupportChain(
            indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
            chat=RunnableLambda(never),
        )
    )
    first = service.turn("new", "它的保修期呢？")
    assert first.response.result.reason == "missing_context"
    assert first.response.retrieval_passes == first.response.generations == 0
    service.reset("new")
    assert service.history("new") == ()
    after = service.turn("new", "它的保修期呢？")
    assert after.response.result.reason == "missing_context"
