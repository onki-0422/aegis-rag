"""Small-corpus reference index. Each instance owns one isolated local collection."""

import math
from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from aegisrag.retrieval.dense import Embedder
from aegisrag.retrieval.lexical import Corpus, Hit, check_k


def _vector(values: Sequence[float], dimension: int) -> list[float]:
    if (
        len(values) != dimension
        or not all(math.isfinite(x) for x in values)
        or not any(values)
    ):
        raise ValueError("expected finite nonzero vector of index dimension")
    return list(values)


class DenseIndex:
    def __init__(self, corpus: Corpus, encoder: Embedder, dimension: int):
        if type(dimension) is not int or dimension < 1:
            raise ValueError("expected a positive embedding dimension")
        self.snapshot = corpus.snapshot
        self._chunks = {c.id: c for c in corpus.chunks}
        self._encoder = encoder
        self._dimension = dimension
        self._client = QdrantClient(":memory:")
        try:
            self._client.create_collection(
                self.snapshot,
                vectors_config=models.VectorParams(
                    size=dimension, distance=models.Distance.COSINE
                ),
            )
            self.upsert()
        except Exception:
            self.close()
            raise

    def upsert(self) -> None:
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, c.id)),
                vector=_vector(self._encoder.embed(c.text).vector, self._dimension),
                payload={"chunk_id": c.id},
            )
            for c in self._chunks.values()
        ]
        if points:
            self._client.upsert(self.snapshot, points, wait=True)

    def search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        if not self._chunks:
            return []
        vector = _vector(self._encoder.embed(query).vector, self._dimension)
        # Retrieve all scores in local reference mode to resolve ties even at the cutoff.
        matches = self._client.query_points(
            self.snapshot, query=vector, limit=len(self._chunks)
        ).points
        hits = [
            Hit(self._chunks[p.payload["chunk_id"]], p.score, "dense") for p in matches
        ]
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:k]

    def close(self) -> None:
        self._client.close()
