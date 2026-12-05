"""One offline QA turn with AegisRAG retrieval and a local llama.cpp generator."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from aegisrag.adapters.llama_cpp import LocalChat
from aegisrag.baseline import run
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.retrieval.lexical import Corpus, LexicalIndex, read_documents

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--device", required=True)
    cache = Path(".uv-cache/smol-chat")
    parser.add_argument(
        "--executable", type=Path, default=cache / "b12058/llama-completion.exe"
    )
    parser.add_argument(
        "--model", type=Path, default=cache / "SmolLM2-135M-Instruct-Q3_K_M.gguf"
    )
    args = parser.parse_args()
    corpus = Corpus.build(read_documents(Path(__file__).parent / "corpus"))
    request = QueryRequest(
        1,
        "sample",
        args.question,
        "conventional",
        corpus.snapshot,
        "bm25-smollm2-q3",
        Budget(2, 1, 1),
    )
    report = run(
        request,
        indexes={"lexical": LexicalIndex(corpus)},
        generator=LocalChat(args.executable, args.model, args.device),
        k=1,
    )
    print(
        json.dumps(
            {
                "result": asdict(report.result),
                "generations": report.generations,
                "source": report.hits[0].chunk.document if report.hits else None,
            },
            ensure_ascii=False,
        )
    )
