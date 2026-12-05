"""Optional bounded local Cross-Encoder ranking over fused evidence leaves."""

import hashlib
import math
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter
from typing import Protocol

from aegisrag.execution import record
from aegisrag.retrieval.lexical import Hit, check_k, digest

MMARCO_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
_MMARCO_FILES = {
    "config.json": "cc2cfe51aa3fd759d21d21acf5dfd6994aa67a3c9210636d22e143699d336c77",
    "model.safetensors": "5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    "tokenizer_config.json": "e7fbfbfa6347b4e414c1cee50d142e2c2f9a895dad68b068ae83a8b564c3837e",
}


class PairScorer(Protocol):
    revision: str
    weight_sha256: str

    def score_pairs(self, query: str, passages: list[str]) -> list[float]: ...


class CandidateIndex(Protocol):
    snapshot: str
    chunks: tuple
    manifest: dict

    def search_candidates(self, query: str, k: int) -> list[Hit]: ...


class LocalMMARCOScorer:
    """Load the pinned model locally and reject input truncation."""

    revision = MMARCO_REVISION
    weight_sha256 = _MMARCO_FILES["model.safetensors"]

    def __init__(self, directory: Path):
        root = directory.resolve(strict=True)
        for name, expected in _MMARCO_FILES.items():
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("reranker model path escapes configured directory")
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"reranker model file mismatch: {name}")
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            str(root), device="cpu", local_files_only=True,
            trust_remote_code=False, max_length=512,
        )
        if self.model.max_seq_length != 512:
            raise ValueError("reranker model token limit mismatch")

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if len(passages) > 20:
            raise ValueError("reranker candidate width exceeds frozen limit")
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        encoded = self.model.tokenizer(
            [query] * len(passages), passages, truncation=False, add_special_tokens=True,
        )
        if any(len(tokens) > 512 for tokens in encoded["input_ids"]):
            raise ValueError("reranker pair exceeds 512 token limit")
        values = self.model.predict(pairs, batch_size=4, show_progress_bar=False)
        return [float(value) for value in values]


class CrossEncoderEvidenceIndex:
    """Rerank at most 20 fused leaves; fallback requires explicit opt-in."""

    def __init__(self, candidates: CandidateIndex, scorer: PairScorer, *,
                 allow_fallback: bool = False):
        self.snapshot = candidates.snapshot
        self.chunks = candidates.chunks
        self.candidates = candidates
        self.scorer = scorer
        self.allow_fallback = allow_fallback
        self.manifest = dict(candidates.manifest)
        self.manifest["reranker_revision"] = scorer.revision
        self.manifest["reranker_sha256"] = scorer.weight_sha256
        self.manifest["reranker_limit"] = 512
        self.manifest["fingerprint"] = digest(
            "cross-encoder-evidence-v1", candidates.manifest["fingerprint"],
            scorer.revision, scorer.weight_sha256, 512, 4, 20,
        )
        self._last_rerank: ContextVar[dict | None] = ContextVar("last_rerank", default=None)

    @property
    def last_rerank(self) -> dict:
        return self._last_rerank.get() or {}

    def search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        if k > 4:
            raise ValueError("reranker final evidence width exceeds frozen limit")
        fused = self.candidates.search_candidates(query, 20)
        started = perf_counter()
        try:
            passages = [" ".join(part for part in (hit.chunk.context, hit.chunk.text) if part)
                        for hit in fused]
            scores = self.scorer.score_pairs(query, passages)
            if len(scores) != len(fused) or not all(math.isfinite(score) for score in scores):
                raise ValueError("invalid rerank score count or value")
        except (ValueError, TimeoutError, RuntimeError, OSError) as exc:
            if not self.allow_fallback:
                record("rerank", requested="hybrid_rerank", actual="error",
                       status="error", reason=type(exc).__name__,
                       elapsed_ms=(perf_counter() - started) * 1000)
                raise
            reason = ("rerank_input_limit" if isinstance(exc, ValueError) and "token limit" in str(exc)
                      else "invalid_rerank_score" if isinstance(exc, ValueError)
                      else "rerank_timeout" if isinstance(exc, TimeoutError)
                      else "rerank_failed")
            hits = fused[:k]
            result = {"requested": "hybrid_rerank", "actual": "hybrid",
                      "reason": reason, "fused": [hit.chunk.id for hit in fused],
                      "selected": [hit.chunk.id for hit in hits]}
            self._last_rerank.set(result)
            record("rerank", status="fallback", **result,
                   elapsed_ms=(perf_counter() - started) * 1000)
            return hits
        order = sorted(range(len(fused)), key=lambda i: (-scores[i], fused[i].chunk.id))
        hits = [Hit(fused[i].chunk, scores[i], "cross_encoder") for i in order[:k]]
        result = {"requested": "hybrid_rerank", "actual": "hybrid_rerank",
                  "fused": [hit.chunk.id for hit in fused],
                  "selected": [hit.chunk.id for hit in hits],
                  "scores": [scores[i] for i in order]}
        self._last_rerank.set(result)
        record("rerank", status="completed", **result,
               elapsed_ms=(perf_counter() - started) * 1000)
        return hits
