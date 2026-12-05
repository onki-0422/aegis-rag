"""LangChain callable for one evidence-grounded customer support turn."""

from dataclasses import dataclass

from langchain_core.runnables import Runnable, RunnableLambda

from aegisrag.adapters.langchain import LangChainGenerator
from aegisrag.baseline import EvidenceGate, GateDecision, Generator, Index, Run, run
from aegisrag.contracts import AnswerResult, QueryRequest
from aegisrag.conversation_state import ConversationState
from aegisrag.coverage import CoverageReport
from aegisrag.dialogue import ClarificationField, source_choice
from aegisrag.grounded import _query_terms, _terms
from aegisrag.retrieval.lexical import Hit


@dataclass(frozen=True)
class Source:
    document: str
    passage: str
    claim: str
    start: int
    end: int


@dataclass(frozen=True)
class SupportResponse:
    result: AnswerResult
    message: str
    sources: tuple[Source, ...]
    retrieval_passes: int
    generations: int
    gate: GateDecision | None = None
    clarification: ClarificationField | None = None
    evidence: tuple[Hit, ...] = ()
    conversation_state: ConversationState | None = None
    evidence_coverage: CoverageReport | None = None

    def context_wire(self):
        return response_context(self.conversation_state, self.evidence_coverage)


def response_context(state: ConversationState | None, coverage: CoverageReport | None) -> dict:
    payload = {}
    if state is not None:
        payload["conversation_state"] = state.to_wire()
    if coverage is not None:
        payload["evidence_coverage"] = coverage.to_wire()
    return payload


class SupportChain:
    """Run the existing retrieval path through a LangChain Runnable interface."""

    def __init__(
        self,
        *,
        indexes: dict[str, Index],
        chat: Runnable | None = None,
        generator: Generator | None = None,
        gate: EvidenceGate | None = None,
        strategy: str = "lexical",
        k: int = 3,
    ) -> None:
        if (chat is None) == (generator is None):
            raise ValueError("supply exactly one chat or generator")
        self.indexes = indexes
        self.generator = LangChainGenerator(chat) if chat is not None else generator
        self.gate = gate
        self.strategy = strategy
        self.k = k
        self.runnable = RunnableLambda(self._answer)

    def invoke(self, request: QueryRequest) -> SupportResponse:
        return self.runnable.invoke(request)

    def _answer(self, request: QueryRequest) -> SupportResponse:
        report = run(
            request,
            indexes=self.indexes,
            generator=self.generator,
            gate=self.gate,
            strategy=self.strategy,
            k=self.k,
        )
        result = report.result
        if result.status != "error" and report.generations:
            relevant = [Source(h.chunk.document, h.chunk.text, h.chunk.text,
                               h.chunk.start, h.chunk.end) for h in report.hits
                        if _query_terms(request.query) & _terms(h.chunk.text)]
            choice = source_choice(relevant)
            if choice and choice.extract(request.query) is None:
                return SupportResponse(
                    AnswerResult(1, "abstained", None, (), "needs_clarification"),
                    choice.question, (), report.retrieval_passes, report.generations,
                    report.gate, choice, tuple(report.hits),
                )
        return format_response(report)


def format_response(report: Run) -> SupportResponse:
    """Check source text and offsets at the shared customer response boundary."""
    result = report.result
    chunks = {hit.chunk.id: hit.chunk for hit in report.hits}
    sources = []
    for citation in result.citations:
        chunk = chunks[citation.chunk_id]
        quoted = chunk.text[
            citation.start - chunk.start : citation.end - chunk.start
        ]
        if quoted != citation.claim:
            result = AnswerResult(1, "error", None, (), "invalid_provider_data")
            sources = []
            break
        sources.append(
            Source(
                chunk.document,
                chunk.text,
                citation.claim,
                citation.start,
                citation.end,
            )
        )
    if result.status == "answered":
        message = report.message or result.answer
    elif result.status == "abstained":
        message = ("我查到的资料不足以确认这一点。"
                   if result.reason in {"insufficient_evidence", "synthesis_not_supported"}
                   else "根据现有政策无法确定。")
    else:
        message = "本次查询未能完成。"
    return SupportResponse(
        result,
        message,
        tuple(sources),
        report.retrieval_passes,
        report.generations,
        report.gate,
        evidence=tuple(report.hits),
    )
