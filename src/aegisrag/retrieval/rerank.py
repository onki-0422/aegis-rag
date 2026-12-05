"""Opt-in, inspectable candidate reranking over source-aligned evidence."""

import re
from dataclasses import dataclass

from aegisrag.baseline import Index
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Hit, check_k, support_tokens

_MODEL = re.compile(r"\b[A-Z]{1,6}[- ]?\d+(?:[- ]?[A-Z][A-Z0-9-]*)?\b")
_SHIP = {"ship", "dispatch", "carrier", "发货", "承运"}
_DELIVER = {"deliver", "delivery", "receive", "arrival", "签收", "送达"}
_ACTION = {"contact", "provide", "send", "submit", "upload", "取消", "提供", "提交"}
_NEGATION = re.compile(r"\b(?:not|cannot|can't|never|unsupported)\b|不支持|不能|无法", re.IGNORECASE)
_EXCEPTION = re.compile(r"\b(?:except|unless|however)\b|除外|例外|但", re.IGNORECASE)


@dataclass(frozen=True)
class RankedCandidate:
    hit: Hit
    score: float
    lexical_rank: int | None
    dense_rank: int | None
    features: tuple[str, ...]


def _models(text: str) -> set[str]:
    return {match.group().replace(" ", "").replace("-", "").casefold() for match in _MODEL.finditer(text)}


def _features(query: str, hit: Hit) -> tuple[float, tuple[str, ...]]:
    words = set(support_tokens(query))
    evidence = hit.chunk.context + " " + hit.chunk.text
    evidence_words = set(support_tokens(evidence))
    flags = []
    score = 0.0
    query_models = _models(query)
    evidence_models = _models(evidence)
    if query_models:
        if query_models & evidence_models:
            flags.append("exact_model")
            score += 3.0
        elif evidence_models:
            flags.append("different_model")
            score -= 4.0
    if words & _SHIP and evidence_words & _SHIP:
        flags.append("shipping_condition")
        score += 2.0
    elif words & _SHIP and evidence_words & _DELIVER and not evidence_words & _SHIP:
        flags.append("delivery_mismatch")
        score -= 2.0
    if words & _DELIVER and evidence_words & _DELIVER:
        flags.append("delivery_condition")
        score += 2.0
    if words & _ACTION and evidence_words & _ACTION:
        flags.append("required_action")
        score += 1.0
    if _NEGATION.search(query) and _NEGATION.search(hit.chunk.text):
        flags.append("negation_match")
        score += 1.0
    if _EXCEPTION.search(query) and _EXCEPTION.search(hit.chunk.text):
        flags.append("exception_match")
        score += 1.0
    return score, tuple(flags)


class CandidateRerankIndex:
    """Merge a broad lexical pool with optional local dense hits, then select k."""

    def __init__(
        self, lexical: EvidenceIndex, dense: Index | None = None, *,
        candidate_k: int = 20,
    ) -> None:
        check_k(candidate_k)
        if dense is not None and dense.snapshot != lexical.snapshot:
            raise ValueError("dense and lexical indexes must share a snapshot")
        self.lexical = lexical
        self.dense = dense
        self.snapshot = lexical.snapshot
        self.candidate_k = candidate_k
        self.last_candidates: tuple[RankedCandidate, ...] = ()
        self.last_selected: tuple[RankedCandidate, ...] = ()

    def search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        lexical_hits = self.lexical.search_candidates(query, max(k, self.candidate_k))
        dense_hits = self.dense.search(query, max(k, self.candidate_k)) if self.dense else []
        merged: dict[str, tuple[Hit, int | None, int | None]] = {}
        for rank, hit in enumerate(lexical_hits, 1):
            merged[hit.chunk.id] = (hit, rank, None)
        for rank, hit in enumerate(dense_hits, 1):
            previous = merged.get(hit.chunk.id)
            if previous is None:
                merged[hit.chunk.id] = (hit, None, rank)
            else:
                merged[hit.chunk.id] = (previous[0], previous[1], rank)
        ranked = []
        seen_text: set[tuple[str, str]] = set()
        for hit, lexical_rank, dense_rank in merged.values():
            content_key = (hit.chunk.document, re.sub(r"\W+", "", hit.chunk.text).casefold())
            if content_key in seen_text:
                continue
            seen_text.add(content_key)
            feature_score, flags = _features(query, hit)
            rank_score = (
                (4.0 / lexical_rank if lexical_rank else 0.0)
                + (3.0 / dense_rank if dense_rank else 0.0)
            )
            ranked.append(RankedCandidate(
                hit, rank_score + feature_score, lexical_rank, dense_rank, flags,
            ))
        ranked.sort(key=lambda item: (-item.score, item.hit.chunk.id))
        self.last_candidates = tuple(ranked)
        selected = []
        seen_documents = set()
        for candidate in ranked:
            if candidate.hit.chunk.document not in seen_documents:
                selected.append(candidate)
                seen_documents.add(candidate.hit.chunk.document)
                if len(selected) == k:
                    break
        if len(selected) < k:
            selected_ids = {candidate.hit.chunk.id for candidate in selected}
            selected.extend(
                candidate for candidate in ranked
                if candidate.hit.chunk.id not in selected_ids
            )
        self.last_selected = tuple(selected[:k])
        return [Hit(candidate.hit.chunk, candidate.score, "reranked") for candidate in self.last_selected]
