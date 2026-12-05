"""Local article-level retrieval ablations on revealed Phase 05 labels."""

import argparse
import json
import math
import statistics
import time
from contextlib import closing, nullcontext
from pathlib import Path

from aegisrag.adapters.qdrant import DenseIndex
from aegisrag.diagnostics import (
    ROOT,
    _output_path,
    code_fingerprint,
    git_revision,
    sha256,
)
from aegisrag.retrieval.dense import LocalEncoder
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus, read_documents
from aegisrag.retrieval.rerank import CandidateRerankIndex


def _percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return round(values[lower] + (values[upper] - values[lower]) * (position - lower), 3)


def _record(case: dict, variant: str, hits, candidates, latency_ms: float) -> dict:
    expected = case["source"]
    documents = [hit.chunk.document for hit in hits]
    source_rank = next((rank for rank, name in enumerate(documents, 1) if name == expected), None)
    return {
        "schema_version": 1, "kind": "case", "evaluation_class": "revealed_regression",
        "id": case["id"], "variant": variant, "expected_source": expected,
        "source_rank": source_rank,
        "candidate_source_present": expected in candidates,
        "failure_stage": (
            "absent_from_candidates" if expected not in candidates else
            "below_final_four" if source_rank is None or source_rank > 4 else
            "selected_in_final_four"
        ),
        "recall_at_5": source_rank is not None and source_rank <= 5,
        "recall_at_10": source_rank is not None and source_rank <= 10,
        "recall_at_20": source_rank is not None and source_rank <= 20,
        "reciprocal_rank": round(1 / source_rank, 6) if source_rank else 0.0,
        "ndcg_at_20": round(1 / math.log2(source_rank + 1), 6) if source_rank else 0.0,
        "unique_documents_at_4": len(set(documents[:4])),
        "latency_ms": latency_ms,
    }


def evaluate(cases: list[dict], evidence: EvidenceIndex, dense=None) -> tuple[list[dict], list[dict]]:
    reranker = CandidateRerankIndex(evidence, candidate_k=20)
    hybrid = CandidateRerankIndex(evidence, dense, candidate_k=20) if dense else None
    rows = []
    for case in cases:
        question = case["question"]
        started = time.perf_counter()
        baseline = evidence.search(question, 20)
        rows.append(_record(case, "bm25", baseline,
                            {hit.chunk.document for hit in baseline},
                            round((time.perf_counter() - started) * 1000, 3)))
        started = time.perf_counter()
        reranked = reranker.search(question, 20)
        rows.append(_record(case, "bm25_rerank", reranked,
                            {item.hit.chunk.document for item in reranker.last_candidates},
                            round((time.perf_counter() - started) * 1000, 3)))
        if dense and hybrid:
            started = time.perf_counter()
            combined = hybrid.search(question, 20)
            rows.append(_record(case, "hybrid_rerank", combined,
                                {item.hit.chunk.document for item in hybrid.last_candidates},
                                round((time.perf_counter() - started) * 1000, 3)))
    summary = []
    for variant in sorted({row["variant"] for row in rows}):
        subset = [row for row in rows if row["variant"] == variant]
        summary.append({
            "schema_version": 1, "kind": "summary", "variant": variant,
            "evaluation_class": "revealed_regression", "denominator": len(subset),
            "recall_at_5": sum(row["recall_at_5"] for row in subset),
            "recall_at_10": sum(row["recall_at_10"] for row in subset),
            "recall_at_20": sum(row["recall_at_20"] for row in subset),
            "mrr_at_20": round(statistics.mean(row["reciprocal_rank"] for row in subset), 6),
            "ndcg_at_20": round(statistics.mean(row["ndcg_at_20"] for row in subset), 6),
            "mean_unique_documents_at_4": round(statistics.mean(row["unique_documents_at_4"] for row in subset), 3),
            "p50_latency_ms": _percentile([row["latency_ms"] for row in subset], 0.5),
            "p95_latency_ms": _percentile([row["latency_ms"] for row in subset], 0.95),
        })
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dense-model-dir", type=Path)
    args = parser.parse_args()
    output = _output_path(args.output)
    documents = read_documents(args.corpus)
    corpus = Corpus.build(documents)
    evidence = EvidenceIndex(corpus, documents)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases or not all(
        case.get("source") in documents and isinstance(case.get("question"), str)
        for case in cases
    ):
        raise ValueError("cases must be nonempty, source-labeled JSON")
    model_path = args.dense_model_dir.resolve(strict=True) if args.dense_model_dir else None
    dense_context = (
        closing(DenseIndex(evidence, LocalEncoder(model_path), 384))
        if model_path else nullcontext(None)
    )
    with dense_context as dense:
        rows, summaries = evaluate(cases, evidence, dense)
    header = {
        "schema_version": 1, "kind": "run", "evaluation_class": "revealed_regression",
        "code_tree_sha256": code_fingerprint(), "git_revision": git_revision(),
        "lock_sha256": sha256(ROOT / "uv.lock"), "corpus_snapshot": corpus.snapshot,
        "cases_sha256": sha256(args.cases), "dense_model_sha256":
        sha256(model_path / "model.safetensors") if model_path else None,
        "candidate_k": 20, "final_k": 4,
        "metric_unit": "designated source article", "case_count": len(cases),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for item in (header, *rows, *summaries):
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "sha256": sha256(output),
                      "summaries": summaries}, ensure_ascii=False))


if __name__ == "__main__":
    main()
