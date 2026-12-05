"""Offline ingest/query entry point: python -m aegisrag.cli --help."""

import argparse
import json
import os
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from aegisrag.baseline import ExtractiveGenerator, run
from aegisrag.contracts import Budget, QueryRequest
from aegisrag.retrieval.lexical import (
    Corpus,
    LexicalIndex,
    policy_tokens,
    read_documents,
    tokens,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest="command")
    ingest = commands.add_parser("ingest")
    ingest.add_argument("source", type=Path)
    ingest.add_argument("index", type=Path)
    ingest.add_argument("--size", default=512, type=int)
    ingest.add_argument("--overlap", default=64, type=int)
    query = commands.add_parser("query")
    query.add_argument("index", type=Path)
    query.add_argument("question")
    query.add_argument(
        "--strategy", choices=("lexical", "dense", "fused"), default="lexical"
    )
    query.add_argument("--model-dir", type=Path)
    query.add_argument(
        "--gguf", type=Path, help="generate a verified quote using local llama.cpp"
    )
    query.add_argument("--llama-executable", type=Path)
    query.add_argument("--device", help="llama.cpp device, e.g. Vulkan1 or none")
    query.add_argument("-k", type=int, default=3)
    args = parser.parse_args(argv)
    if (
        args.command == "query"
        and any((args.gguf, args.llama_executable, args.device))
        and not all((args.gguf, args.llama_executable, args.device))
    ):
        parser.error(
            "--gguf, --llama-executable and --device must be supplied together"
        )

    if args.command == "ingest":
        if args.index.suffix.lower() != ".json":
            parser.error("use a .json snapshot path")
        if args.index.exists():
            prior = json.loads(args.index.read_text(encoding="utf-8"))
            if (
                not isinstance(prior, dict)
                or prior.get("format") != "aegisrag-corpus-v1"
            ):
                parser.error("destination contains unrelated data")
        docs = read_documents(args.source)
        corpus = Corpus.build(docs, args.size, args.overlap)
        data = {
            "format": "aegisrag-corpus-v1",
            "snapshot": corpus.snapshot,
            "documents": docs,
            "size": args.size,
            "overlap": args.overlap,
        }
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=args.index.parent, delete=False
        ) as fp:
            temp = Path(fp.name)
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, args.index)
        finally:
            temp.unlink(missing_ok=True)
        print(json.dumps({"snapshot": corpus.snapshot, "chunks": len(corpus.chunks)}))
        return

    data = json.loads(args.index.read_text(encoding="utf-8"))
    if data["format"] != "aegisrag-corpus-v1":
        parser.error("unknown snapshot format")
    corpus = Corpus.build(data["documents"], data["size"], data["overlap"])
    if corpus.snapshot != data["snapshot"]:
        parser.error("snapshot integrity check failed")
    with ExitStack() as stack:
        indexes = {}
        if args.strategy != "dense":
            indexes["lexical"] = LexicalIndex(
                corpus, tokenize=policy_tokens if args.gguf else tokens
            )
        if args.strategy != "lexical":
            if not args.model_dir:
                parser.error("dense and fused retrieval require --model-dir")
            from aegisrag.adapters.qdrant import DenseIndex
            from aegisrag.retrieval.dense import LocalEncoder

            encoder = LocalEncoder(args.model_dir)
            dim = encoder.model.get_embedding_dimension()
            dense = DenseIndex(corpus, encoder, dim)
            stack.callback(dense.close)
            indexes["dense"] = dense
        request = QueryRequest(
            1,
            "cli",
            args.question,
            "conventional",
            corpus.snapshot,
            args.strategy,
            Budget(2, 1, 1),
        )
        generator = ExtractiveGenerator()
        if args.gguf:
            from aegisrag.adapters.llama_cpp import LocalChat

            generator = LocalChat(args.llama_executable, args.gguf, args.device)
        report = run(
            request,
            indexes=indexes,
            generator=generator,
            strategy=args.strategy,
            k=args.k,
        )
        chunks = {hit.chunk.id: hit.chunk for hit in report.hits}
        sources = [
            {
                "document": chunks[c.chunk_id].document,
                "passage": chunks[c.chunk_id].text,
                "start": c.start,
                "end": c.end,
            }
            for c in report.result.citations
        ]
        message = report.result.answer
        if report.result.status == "abstained":
            message = "根据现有政策无法确定。"
        elif report.result.status == "error":
            message = "本次查询未能完成。"
        print(
            json.dumps(
                {
                    "snapshot": corpus.snapshot,
                    **asdict(report),
                    "message": message,
                    "sources": sources,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
