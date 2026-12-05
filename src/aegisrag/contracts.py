"""Version 1 wire contracts. Evidence offsets count normalized Unicode characters."""

import json
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from typing import Literal


def _text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")


def _version(version: int) -> None:
    if type(version) is not int or version != 1:
        raise ValueError("unsupported schema_version")


@dataclass(frozen=True)
class Budget:
    steps: int
    retrievals: int
    generations: int

    def __post_init__(self) -> None:
        for field, cap in asdict(self).items():
            if type(cap) is not int or cap < 0:
                raise ValueError(f"{field} must be a nonnegative integer")


@dataclass(frozen=True)
class QueryRequest:
    schema_version: int
    request_id: str
    query: str
    mode: Literal["conventional", "fixed", "adaptive"]
    corpus_snapshot: str
    config_id: str
    budget: Budget

    def __post_init__(self) -> None:
        _version(self.schema_version)
        for field in ("request_id", "query", "corpus_snapshot", "config_id"):
            _text(getattr(self, field), field)
        if self.mode not in ("conventional", "fixed", "adaptive"):
            raise ValueError("unknown mode")
        if not isinstance(self.budget, Budget):
            raise TypeError("expected a Budget")

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str, *, snapshots: Collection[str]) -> "QueryRequest":
        fields = json.loads(raw)
        request = cls(**(fields | {"budget": Budget(**fields["budget"])}))
        if request.corpus_snapshot not in snapshots:
            raise ValueError("unknown corpus snapshot")
        return request


@dataclass(frozen=True)
class Citation:
    claim: str
    chunk_id: str
    start: int
    end: int

    def __post_init__(self) -> None:
        _text(self.claim, "claim")
        _text(self.chunk_id, "chunk_id")
        if type(self.start) is not int or type(self.end) is not int:
            raise ValueError("citation offsets must be integers")
        if not 0 <= self.start < self.end:
            raise ValueError("expected nonempty half-open citation span")


@dataclass(frozen=True)
class AnswerResult:
    schema_version: int
    status: Literal["answered", "abstained", "error"]
    answer: str | None
    citations: tuple[Citation, ...]
    reason: str

    def __post_init__(self) -> None:
        _version(self.schema_version)
        _text(self.reason, "reason")
        if not isinstance(self.citations, tuple) or not all(
            isinstance(c, Citation) for c in self.citations
        ):
            raise ValueError("expected a tuple of citations")
        if self.status == "answered":
            _text(self.answer, "answer")
            if not self.citations or any(
                c.claim not in self.answer for c in self.citations
            ):
                raise ValueError("expected citations linked to answer text")
        elif self.status in ("abstained", "error"):
            if self.answer is not None or self.citations:
                raise ValueError("non-answer must have null answer and empty citations")
        else:
            raise ValueError("unknown terminal status")

    def validate_evidence(self, evidence: Mapping[str, tuple[int, int]]) -> None:
        """Check citations against retrieved chunks' absolute source intervals."""
        for citation in self.citations:
            bounds = evidence.get(citation.chunk_id)
            if bounds is None or not (
                bounds[0] <= citation.start < citation.end <= bounds[1]
            ):
                raise ValueError("citation outside retrieved evidence")

    def to_json(self, *, evidence: Mapping[str, tuple[int, int]]) -> str:
        self.validate_evidence(evidence)
        return json.dumps(asdict(self))

    @classmethod
    def from_json(
        cls, raw: str, *, evidence: Mapping[str, tuple[int, int]]
    ) -> "AnswerResult":
        fields = json.loads(raw)
        if not isinstance(fields["citations"], list):
            raise TypeError("citations must be a JSON array")
        fields["citations"] = tuple(Citation(**item) for item in fields["citations"])
        result = cls(**fields)
        result.validate_evidence(evidence)
        return result
