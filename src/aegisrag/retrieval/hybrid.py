"""Optional source-aligned BM25 and local multilingual dense retrieval."""

import hashlib
import math
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter
from typing import Protocol

from aegisrag.baseline import fuse
from aegisrag.execution import record
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Hit, check_k, digest

E5_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
_E5_FILES = {
    "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
}


class TextEncoder(Protocol):
    dimension: int

    def encode_texts(self, texts: list[str]) -> list[tuple[float, ...]]: ...


class LocalE5Encoder:
    """Load only the locally verified E5 revision; never fetch at runtime."""

    dimension = 384
    revision = E5_REVISION
    weight_sha256 = _E5_FILES["model.safetensors"]

    def __init__(self, directory: Path):
        root = directory.resolve(strict=True)
        for name, expected in _E5_FILES.items():
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("embedding model path escapes configured directory")
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"embedding model file mismatch: {name}")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            str(root), device="cpu", local_files_only=True, trust_remote_code=False
        )
        if self.model.get_embedding_dimension() != self.dimension:
            raise ValueError("embedding model dimension mismatch")
        if self.model.max_seq_length != 512:
            raise ValueError("embedding model token limit mismatch")

    def encode_texts(self, texts: list[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        lengths = self.model.tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        if any(len(tokens) > 512 for tokens in lengths):
            raise ValueError("embedding input exceeds 512 token limit")
        values = self.model.encode(
            texts, batch_size=4, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return [tuple(float(value) for value in row) for row in values]


def _unit(values: tuple[float, ...], dimension: int) -> tuple[float, ...]:
    if len(values) != dimension or not all(math.isfinite(value) for value in values):
        raise ValueError("embedding dimension or finite-value mismatch")
    norm = math.sqrt(sum(value * value for value in values))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("embedding vector must be finite and nonzero")
    return tuple(value / norm for value in values)


class HybridEvidenceIndex:
    """Rebuild an in-memory dense lane from exactly the lexical evidence leaves."""

    def __init__(self, lexical: EvidenceIndex, encoder: TextEncoder, *,
                 model_revision: str, model_sha256: str, dimension: int = 384,
                 expected_fingerprint: str | None = None):
        if encoder.dimension != dimension or dimension < 1:
            raise ValueError("embedding dimension mismatch")
        if not model_revision or not model_sha256:
            raise ValueError("embedding model identity is required")
        self.snapshot = lexical.snapshot
        self.chunks = lexical.chunks
        self.lexical = lexical
        self.encoder = encoder
        self.dimension = dimension
        leaf_identity = [(chunk.id, chunk.document, chunk.revision, chunk.start, chunk.end)
                         for chunk in self.chunks]
        fingerprint = digest("hybrid-evidence-v1", self.snapshot, "evidence-line-v1",
                             leaf_identity, model_revision, model_sha256, dimension,
                             "query: ", "passage: ", "l2", 512)
        if expected_fingerprint is not None and expected_fingerprint != fingerprint:
            raise ValueError("derived index identity mismatch; rebuild explicitly")
        self.manifest = {
            "snapshot": self.snapshot, "evidence_version": "evidence-line-v1",
            "leaf_count": len(self.chunks), "model_revision": model_revision,
            "model_sha256": model_sha256, "dimension": dimension,
            "query_prefix": "query: ", "document_prefix": "passage: ",
            "normalization": "l2", "token_limit": 512, "fingerprint": fingerprint,
        }
        passages = ["passage: " + " ".join(part for part in (c.context, c.text) if part)
                    for c in self.chunks]
        vectors = encoder.encode_texts(passages)
        if len(vectors) != len(self.chunks):
            raise ValueError("embedding count does not match evidence leaves")
        self._vectors = tuple(_unit(tuple(v), dimension) for v in vectors)
        self._last_lanes: ContextVar[dict | None] = ContextVar("hybrid_last_lanes", default=None)

    @property
    def last_lanes(self) -> dict:
        return self._last_lanes.get() or {}

    def dense_search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        if not self.chunks:
            return []
        encoded = self.encoder.encode_texts(["query: " + query])
        if len(encoded) != 1:
            raise ValueError("expected exactly one query embedding")
        vector = _unit(tuple(encoded[0]), self.dimension)
        scores = [sum(left * right for left, right in zip(vector, row, strict=True))
                  for row in self._vectors]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.chunks[i].id))[:k]
        return [Hit(self.chunks[i], scores[i], "dense") for i in order]

    def search_candidates(self, query: str, k: int = 20) -> list[Hit]:
        check_k(k)
        if k > 20:
            raise ValueError("hybrid fusion width exceeds frozen limit")
        started = perf_counter()
        lexical = self.lexical.search_candidates(query, 12)
        lexical_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        dense = self.dense_search(query, 12)
        dense_ms = (perf_counter() - started) * 1000
        fused = fuse([lexical, dense], 20)
        hits = fused[:k]
        lanes = {
            "lexical": [hit.chunk.id for hit in lexical],
            "dense": [hit.chunk.id for hit in dense],
            "fused": [hit.chunk.id for hit in fused],
            "selected": [hit.chunk.id for hit in hits],
            "lexical_ms": lexical_ms, "dense_ms": dense_ms,
        }
        self._last_lanes.set(lanes)
        record("retrieval_lanes", requested="hybrid", actual="hybrid", **lanes)
        return hits

    def search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        if k > 4:
            raise ValueError("hybrid final evidence width exceeds frozen limit")
        return self.search_candidates(query, k)
