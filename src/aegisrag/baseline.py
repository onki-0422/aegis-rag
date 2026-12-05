"""Conventional one-pass runner. A fused pass queries both indexes once."""

from dataclasses import dataclass
from typing import Literal, Protocol

from aegisrag.contracts import AnswerResult, Citation, QueryRequest
from aegisrag.retrieval.errors import ContextBudgetError
from aegisrag.retrieval.lexical import Hit, check_k


class Index(Protocol):
    """Return hits in relevance order; score units are adapter-specific."""

    snapshot: str

    def search(self, query: str, k: int) -> list[Hit]: ...


@dataclass(frozen=True)
class CitedReply:
    """Verified customer wording paired with the v1 extractive evidence record."""

    evidence: AnswerResult
    message: str


class Generator(Protocol):
    def answer(self, query: str, hits: list[Hit]) -> AnswerResult | CitedReply: ...


def generation_requirement(generator: Generator) -> int:
    """Reserve the advertised number of model calls before starting generation."""
    underlying = getattr(generator, "generator", generator)
    count = getattr(generator, "required_generations",
                    getattr(underlying, "required_generations", 1))
    if type(count) is not int or count < 1:
        raise ValueError("generator required_generations must be a positive integer")
    return count


def _reported_generations(generator: Generator, reserved: int) -> int:
    underlying = getattr(generator, "generator", generator)
    count = getattr(generator, "last_generations",
                    getattr(underlying, "last_generations", 1))
    if type(count) is not int or not 0 <= count <= reserved:
        raise ValueError("generator reported invalid model call count")
    return count


@dataclass(frozen=True)
class GateDecision:
    outcome: Literal["allow", "abstain", "fallback"]
    reason: str
    probability: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model: str | None = None
    latency_ms: float | None = None
    error_type: str | None = None


class EvidenceGate(Protocol):
    def check(self, query: str, hits: list[Hit]) -> GateDecision: ...


class ExtractiveGenerator:
    """Offline reference generator that quotes the best retrieved chunk."""

    def answer(self, query: str, hits: list[Hit]) -> AnswerResult:
        chunk = hits[0].chunk
        citation = Citation(chunk.text, chunk.id, chunk.start, chunk.end)
        return AnswerResult(1, "answered", chunk.text, (citation,), "quoted_top_chunk")


def fuse(rankings: list[list[Hit]], k: int) -> list[Hit]:
    scores: dict[str, float] = {}
    chunks = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            key = hit.chunk.id
            chunks[key] = hit.chunk
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
    return [
        Hit(chunks[key], scores[key], "fused")
        for key in sorted(scores, key=lambda key: (-scores[key], key))[:k]
    ]


@dataclass
class Run:
    result: AnswerResult
    hits: list[Hit]
    rankings: dict[str, list[Hit]]
    retrieval_passes: int
    generations: int
    gate: GateDecision | None = None
    message: str | None = None


def run(
    request: QueryRequest,
    *,
    indexes: dict[str, Index],
    generator: Generator,
    gate: EvidenceGate | None = None,
    strategy: str = "lexical",
    k: int = 3,
) -> Run:
    check_k(k)
    if request.mode != "conventional" or strategy not in {"lexical", "dense", "fused", "hybrid", "hybrid_rerank"}:
        raise ValueError("unsupported mode or retrieval strategy")
    names = ("lexical", "dense") if strategy == "fused" else (strategy,)
    if any(
        name not in indexes or indexes[name].snapshot != request.corpus_snapshot
        for name in names
    ):
        raise ValueError("missing index for requested snapshot")
    rankings: dict[str, list[Hit]] = {}
    hits: list[Hit] = []
    passes = generations = 0
    gate_decision = None
    message = None
    budget = request.budget
    required = generation_requirement(generator)
    try:
        if budget.steps < 1 or budget.retrievals < 1:
            result = AnswerResult(1, "abstained", None, (), "retrieval_budget")
        else:
            passes = 1
            for name in names:
                rankings[name] = indexes[name].search(request.query, k)
            hits = (
                fuse(list(rankings.values()), k)
                if strategy == "fused"
                else rankings[strategy]
            )
            if not hits:
                result = AnswerResult(1, "abstained", None, (), "no_evidence")
            elif budget.steps < 1 + required or budget.generations < required:
                result = AnswerResult(1, "abstained", None, (), "generation_budget")
            else:
                if gate is not None:
                    gate_decision = gate.check(request.query, hits)
                if gate_decision is not None and gate_decision.outcome == "abstain":
                    result = AnswerResult(1, "abstained", None, (), gate_decision.reason)
                else:
                    try:
                        generated = generator.answer(request.query, hits)
                        if isinstance(generated, CitedReply):
                            result, message = generated.evidence, generated.message
                        else:
                            result = generated
                    finally:
                        generations = _reported_generations(generator, required)
                    result.validate_evidence(
                        {h.chunk.id: (h.chunk.start, h.chunk.end) for h in hits}
                    )
    except ContextBudgetError:
        result = AnswerResult(1, "error", None, (), "context_budget")
    except TimeoutError:
        result = AnswerResult(1, "error", None, (), "provider_timeout")
    except (ConnectionError, OSError, RuntimeError):
        result = AnswerResult(1, "error", None, (), "provider_failed")
    except (ValueError, KeyError, TypeError):
        result = AnswerResult(1, "error", None, (), "invalid_provider_data")
    return Run(result, hits, rankings, passes, generations, gate_decision,
               message if result.status == "answered" else None)
