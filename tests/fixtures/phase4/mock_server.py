"""Offline HTTP server used only to verify the independent platform bridge."""

import argparse
import json
from pathlib import Path

import uvicorn

from aegisrag.api import create_app
from aegisrag.contracts import AnswerResult, Citation
from aegisrag.conversation import ConversationService
from aegisrag.retrieval.lexical import Corpus, LexicalIndex, policy_tokens
from aegisrag.support import SupportChain


class PolicyMock:
    def answer(self, query, hits):
        if "街道地址" in query or "库存" in query:
            return AnswerResult(1, "abstained", None, (), "not_in_policy")
        if "阅读灯" in query and "保修" in query:
            quote = "12 个月"
        elif "画笔" in query and "退货" in query:
            quote = "21 个自然日" if any(
                "21 个自然日" in hit.chunk.text for hit in hits
            ) else "14 个自然日"
        else:
            return AnswerResult(1, "abstained", None, (), "not_in_policy")
        for hit in hits:
            offset = hit.chunk.text.find(quote)
            if offset >= 0:
                citation = Citation(
                    quote,
                    hit.chunk.id,
                    hit.chunk.start + offset,
                    hit.chunk.start + offset + len(quote),
                )
                return AnswerResult(1, "answered", quote, (citation,), "mock_quote")
        return AnswerResult(1, "abstained", None, (), "not_in_policy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    data = json.loads(args.index.read_text(encoding="utf-8"))
    corpus = Corpus.build(data["documents"], data["size"], data["overlap"])
    if data["format"] != "aegisrag-corpus-v1" or corpus.snapshot != data["snapshot"]:
        raise ValueError("invalid snapshot")
    service = ConversationService(
        SupportChain(
            indexes={"lexical": LexicalIndex(corpus, tokenize=policy_tokens)},
            generator=PolicyMock(),
        )
    )
    uvicorn.run(create_app(service), host="127.0.0.1", port=args.port, log_level="error")


if __name__ == "__main__":
    main()
