"""Embedding boundary and optional local CPU model."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class Vector(Protocol):
    @property
    def vector(self) -> Sequence[float]: ...


class Embedder(Protocol):
    def embed(self, text: str) -> Vector: ...


@dataclass(frozen=True)
class LocalVector:
    vector: tuple[float, ...]


class LocalEncoder:
    def __init__(self, directory: Path):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            str(directory.resolve(strict=True)),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
        )

    def embed(self, text: str) -> LocalVector:
        return LocalVector(
            tuple(self.model.encode(text, normalize_embeddings=True).tolist())
        )
