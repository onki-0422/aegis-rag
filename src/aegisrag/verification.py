"""Opt-in source-grounded checks for explicit policy conditions and conflicts."""

import re
from dataclasses import dataclass
from typing import Literal

from aegisrag.baseline import Generator
from aegisrag.contracts import AnswerResult
from aegisrag.grounded import extract
from aegisrag.retrieval.lexical import Hit, support_tokens
from aegisrag.retrieval.rerank import _models

_NEGATIVE = re.compile(r"\b(?:cannot|can't|not|never|no)\b|不支持|不能|无法|不可", re.IGNORECASE)
_POSITIVE = re.compile(r"\b(?:can|allowed|supported|yes)\b|可以|支持", re.IGNORECASE)
_ACTION = re.compile(r"\b(?:contact|provide|send|submit|include|upload)\b|联系客服|提供|提交|上传", re.IGNORECASE)
_EXCEPTION = re.compile(r"\b(?:unless|except|however)\b|除外|例外|但", re.IGNORECASE)
_ASKS_ACTION = re.compile(r"\b(?:what|when|how)\b.*\b(?:do|send|provide|contact|submit|need)\b|怎么办|交什么|提供什么|需要什么", re.IGNORECASE)
_GAP = re.compile(r"本资料(?:不提供|没有|未定义|不承诺)|不能.*查询|不在本资料中承诺")
_STOCK = re.compile(r"\b(?:stock|inventory|availability)\b|库存|剩余数量|还剩多少", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"(?<=[.!?。；])\s+|\n+")
_SOURCE_CLAUSE = re.compile(r"[^.!?。；\n]+[.!?。；]?")
_STOP = {"a", "an", "the", "i", "my", "your", "is", "are", "can", "cannot",
         "not", "be", "do", "does", "with", "and", "or", "to", "of", "in",
         "what", "when", "how", "for", "after", "before", "this", "that"}


@dataclass(frozen=True)
class ClaimDecision:
    claim: str
    outcome: Literal["supported", "contradicted", "insufficient_evidence"]
    reason: str
    evidence_id: str | None


@dataclass(frozen=True)
class VerificationTrace:
    draft_status: str
    draft_reason: str | None
    draft_answer: str | None
    decisions: tuple[ClaimDecision, ...]
    correction_attempted: bool
    corrected_answer: str | None
    final_reason: str | None


def _polarity(text: str) -> int:
    if _NEGATIVE.search(text):
        return -1
    if _POSITIVE.search(text):
        return 1
    return 0


def _topic_terms(text: str) -> set[str]:
    return {word for word in support_tokens(text) if word not in _STOP and len(word) >= 2}


def _temporal_condition(text: str) -> str | None:
    folded = text.casefold()
    if re.search(r"\b(?:before|prior to)\b.{0,24}\b(?:ship|dispatch)", folded) or "发货前" in text:
        return "before_shipping"
    if re.search(r"\b(?:after|once)\b.{0,24}\b(?:ship|dispatch)", folded) or "发货后" in text:
        return "after_shipping"
    if re.search(r"\b(?:after|once)\b.{0,24}\b(?:deliver|receiv)", folded) or "签收后" in text:
        return "after_delivery"
    return None


def _conflicting_hits(query: str, hits: list[Hit]) -> bool:
    query_terms = _topic_terms(query)
    for number, first in enumerate(hits):
        first_text = first.chunk.text
        first_terms = _topic_terms(first_text)
        first_polarity = _polarity(first_text)
        if not first_polarity or len(first_terms & query_terms) < 2:
            continue
        for second in hits[number + 1:]:
            second_text = second.chunk.text
            first_condition = _temporal_condition(first_text)
            second_condition = _temporal_condition(second_text)
            if first_condition and second_condition and first_condition != second_condition:
                continue
            first_models = _models(first_text + " " + first.chunk.context)
            second_models = _models(second_text + " " + second.chunk.context)
            if first_models and second_models and not first_models & second_models:
                continue
            second_terms = _topic_terms(second_text)
            second_polarity = _polarity(second_text)
            if first_polarity == second_polarity or not second_polarity:
                continue
            common = first_terms & second_terms & query_terms
            if len(common) >= 2 and len(first_terms & second_terms) >= 3:
                return True
    return False


def _source_line(claim: str, hit: Hit) -> str:
    start = hit.chunk.text.find(claim)
    if start < 0:
        return ""
    for match in _SOURCE_CLAUSE.finditer(hit.chunk.text):
        if match.start() <= start and match.end() >= start + len(claim):
            return match.group().strip()
    return claim


def _claim_decision(query: str, claim: str, hit: Hit) -> ClaimDecision:
    evidence = hit.chunk.text + " " + hit.chunk.context
    if claim not in hit.chunk.text:
        return ClaimDecision(claim, "insufficient_evidence", "claim_not_in_source", hit.chunk.id)
    models = _models(query)
    if models and not models & _models(evidence):
        return ClaimDecision(claim, "insufficient_evidence", "wrong_or_missing_product", hit.chunk.id)
    question_terms = set(support_tokens(query))
    evidence_terms = set(support_tokens(evidence))
    if "ship" in question_terms and "ship" not in evidence_terms and (
        {"deliver", "delivery", "receive"} & evidence_terms
    ):
        return ClaimDecision(claim, "insufficient_evidence", "shipping_delivery_mismatch", hit.chunk.id)
    source_line = _source_line(claim, hit)
    if _NEGATIVE.search(source_line) and not _NEGATIVE.search(claim):
        return ClaimDecision(claim, "contradicted", "negation_omitted", hit.chunk.id)
    if _ASKS_ACTION.search(query) and _ACTION.search(source_line) and not _ACTION.search(claim):
        return ClaimDecision(claim, "insufficient_evidence", "required_action_omitted", hit.chunk.id)
    if _EXCEPTION.search(source_line) and not _EXCEPTION.search(claim):
        return ClaimDecision(claim, "insufficient_evidence", "exception_omitted", hit.chunk.id)
    if len(_topic_terms(query) & _topic_terms(evidence)) < 2:
        return ClaimDecision(claim, "insufficient_evidence", "weak_topic_match", hit.chunk.id)
    return ClaimDecision(claim, "supported", "explicit_source_match", hit.chunk.id)


def verify(query: str, draft: AnswerResult, hits: list[Hit]) -> tuple[bool, tuple[ClaimDecision, ...], str | None]:
    if _STOCK.search(query) and any(_GAP.search(hit.chunk.text) and _STOCK.search(hit.chunk.text) for hit in hits):
        return False, (ClaimDecision("inventory fact", "insufficient_evidence", "documented_gap", None),), "documented_policy_gap"
    if _conflicting_hits(query, hits):
        return False, (ClaimDecision("policy decision", "contradicted", "conflicting_evidence", None),), "conflicting_evidence"
    if draft.status != "answered" or not draft.answer:
        return True, (), None
    chunks = {hit.chunk.id: hit for hit in hits}
    decisions = []
    for citation in draft.citations:
        hit = chunks.get(citation.chunk_id)
        if hit is None or hit.chunk.text[
            citation.start - hit.chunk.start:citation.end - hit.chunk.start
        ] != citation.claim:
            decisions.append(ClaimDecision(citation.claim, "insufficient_evidence", "invalid_source_slice", citation.chunk_id))
            continue
        for claim in _CLAUSE_SPLIT.split(citation.claim):
            if claim.strip():
                decisions.append(_claim_decision(query, claim.strip(), hit))
    if not decisions or any(decision.outcome != "supported" for decision in decisions):
        return False, tuple(decisions), "unsupported_claim"
    cited_answer = " ".join(citation.claim for citation in draft.citations)
    if " ".join(cited_answer.split()) != " ".join(draft.answer.split()):
        return False, tuple(decisions), "uncited_answer_text"
    return True, tuple(decisions), None


class VerifyingGenerator:
    """One draft plus at most one source-quoted correction; no extra model call."""

    def __init__(self, generator: Generator):
        self.generator = generator
        self.last_trace: VerificationTrace | None = None

    def answer(self, query: str, hits: list[Hit]) -> AnswerResult:
        draft = self.generator.answer(query, hits)
        allowed, decisions, reason = verify(query, draft, hits)
        if allowed:
            self.last_trace = VerificationTrace(
                draft.status, draft.reason, draft.answer, decisions, False, None, draft.reason,
            )
            return draft
        if reason in {"conflicting_evidence", "documented_policy_gap"}:
            result = AnswerResult(1, "abstained", None, (), reason)
            self.last_trace = VerificationTrace(
                draft.status, draft.reason, draft.answer, decisions, False, None, reason,
            )
            return result
        correction = extract(query, hits)
        corrected, correction_decisions, correction_reason = verify(query, correction, hits)
        if corrected and correction.status == "answered":
            result = AnswerResult(1, "answered", correction.answer, correction.citations, "verified_source_correction")
            final_reason = result.reason
        else:
            result = AnswerResult(1, "abstained", None, (), correction_reason or reason or "unsupported_claim")
            final_reason = result.reason
        self.last_trace = VerificationTrace(
            draft.status, draft.reason, draft.answer, decisions + correction_decisions,
            True, correction.answer, final_reason,
        )
        return result
