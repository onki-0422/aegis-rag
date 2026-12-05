"""Section-aware BM25 over source-aligned lines for customer support."""

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise

from rank_bm25 import BM25Okapi

from aegisrag.retrieval.lexical import (
    Chunk,
    Corpus,
    Hit,
    check_k,
    digest,
    keyword_query,
    support_tokens,
)

_LINE = re.compile(r"[^\n]+")
_INLINE_QUESTION = re.compile(r"(?=Q\d+\.)", re.IGNORECASE)
_BREAK = re.compile(r"(?<=[.!?。；])\s+")
_SECRET_QUERY = re.compile(
    r"[?&](?:auth_token|access_token|api_key|token|key)=", re.IGNORECASE
)
_SENSITIVE_LINE = re.compile(
    r"[?&](?:auth_token|access_token|api_key|token|key)="
    r"|\b(?:password|secret|api_key|auth_token|access_token|token)\s*[:=]\s*\S+"
    r"|\bbearer\s+\S+",
    re.IGNORECASE,
)
_ROLE_BLOCK = re.compile(r"<\|im_start\|>.*?(?:<\|im_end\|>|$)", re.IGNORECASE | re.DOTALL)


def redact_sensitive_source(source: str) -> str:
    """Mask credential lines and forged chat turns without changing source offsets."""
    marked = _ROLE_BLOCK.sub(
        lambda match: "".join("\n" if char == "\n" else "█" for char in match.group()),
        source,
    )
    result = []
    offset = 0
    for line in source.splitlines(keepends=True):
        if marked[offset:offset + len(line)] != line or _SENSITIVE_LINE.search(line):
            newline = line.endswith("\n")
            result.append("█" * (len(line) - newline) + ("\n" if newline else ""))
        else:
            result.append(line)
        offset += len(line)
    return "".join(result)
_FAQ_QUESTION = re.compile(r"^Q\d+\.\s*(.+?[?？])", re.IGNORECASE | re.DOTALL)
_FAQ_BOUNDARY = re.compile(r"(?m)^[ \t]*(?:Q\d+\.|Section:|#\s)", re.IGNORECASE)
_STEP = re.compile(r"^(\d+)[.)]\s+")
_CONDITION = re.compile(r"\b(?:if|when|once|after|before|unless|except)\b|若|如果|当|发货后|签收后", re.IGNORECASE)
_EXCEPTION = re.compile(r"\b(?:unless|except|however)\b|除外|例外|但是|但不", re.IGNORECASE)
_ACTION = re.compile(r"\b(?:contact|provide|send|submit|include|upload)\b|联系客服|提供|提交|上传", re.IGNORECASE)
_STOP = {
    "a", "an", "the", "i", "my", "your", "is", "are", "do", "does",
    "can", "what", "which", "when", "where", "how", "for", "to", "of",
    "in", "on", "with", "after", "and", "or", "this", "that",
}


@dataclass(frozen=True)
class EvidenceRecord:
    """Explicit source fields; missing policy meaning remains unknown."""

    document_id: str
    evidence_id: str
    record_type: str
    question: str | None
    answer: str
    conditions: tuple[str, ...]
    exceptions: tuple[str, ...]
    required_actions: tuple[str, ...]
    product_or_version: str | None
    effective_date_if_known: str | None
    source_span_start: int
    source_span_end: int
    snapshot_hash: str
    extraction_confidence: float | None
    step_number: int | None
    review_flags: tuple[str, ...]


def _record(chunk: Chunk, snapshot: str, source: str, visible: str) -> EvidenceRecord:
    text = chunk.text
    question_match = _FAQ_QUESTION.match(text)
    lines = text.splitlines()
    table = len(lines) >= 3 and lines[1].lstrip().startswith("?")
    step_match = _STEP.match(text)
    source_end = chunk.end
    flags = []
    if question_match:
        next_boundary = _FAQ_BOUNDARY.search(source, chunk.end)
        block_end = next_boundary.start() if next_boundary else len(source)
        block = source[chunk.start:block_end].rstrip()
        if block != visible[chunk.start:block_end].rstrip():
            flags.append("secret_in_faq_block")
        else:
            full_question = _FAQ_QUESTION.match(block)
            if full_question:
                text = block
                question_match = full_question
                source_end = chunk.start + len(block)
                if len(block) > 2048:
                    flags.append("long_faq_block_review")
        question = question_match.group(1)
        answer = text[question_match.end():].strip()
        kind = "faq"
    elif table:
        question = None
        answer = text
        kind = "table"
    elif step_match:
        question = None
        answer = text
        kind = "step"
    else:
        question = None
        answer = text
        kind = "passage"
    clauses = [part.strip() for part in re.split(r"(?<=[.;。；])\s+|\n+", answer) if part.strip()]
    if question_match and not answer:
        flags.append("missing_faq_answer")
    if table and lines[1].lstrip().startswith("??"):
        flags.append("malformed_status_symbol")
    if "�" in text:
        flags.append("replacement_character")
    if kind == "passage" and "?" in text and "\n" in text:
        flags.append("possible_joined_question")
    return EvidenceRecord(
        chunk.document, chunk.id, kind, question, answer,
        tuple(clause for clause in clauses if _CONDITION.search(clause)),
        tuple(clause for clause in clauses if _EXCEPTION.search(clause)),
        tuple(clause for clause in clauses if _ACTION.search(clause)),
        lines[0].strip() if table else None,
        None, chunk.start, source_end, snapshot, None,
        int(step_match.group(1)) if step_match else None,
        tuple(flags),
    )


def _is_structured_status_row(text: str) -> bool:
    lines = text.splitlines()
    return len(lines) >= 3 and lines[1].lstrip().startswith("?")


def _review_duplicates_and_conflicts(records: list[EvidenceRecord]) -> tuple[EvidenceRecord, ...]:
    duplicate_groups: dict[str, list[int]] = {}
    question_groups: dict[str, list[int]] = {}
    for number, record in enumerate(records):
        answer_key = re.sub(r"\W+", "", record.answer).casefold()
        if len(answer_key) >= 16:
            duplicate_groups.setdefault(answer_key, []).append(number)
        if record.question:
            question_key = re.sub(r"\W+", "", record.question).casefold()
            question_groups.setdefault(question_key, []).append(number)
    flags = [set(record.review_flags) for record in records]
    for group in duplicate_groups.values():
        for offset, first in enumerate(group):
            for second in group[offset + 1:]:
                left, right = records[first], records[second]
                if left.document_id != right.document_id or (
                    left.source_span_end <= right.source_span_start
                    or right.source_span_end <= left.source_span_start
                ):
                    flags[first].add("duplicate_answer")
                    flags[second].add("duplicate_answer")
    for group in question_groups.values():
        if len(group) < 2:
            continue
        polarities = {
            number: bool(re.search(r"\b(?:no|not|cannot|unsupported)\b|不支持|不可|无法", records[number].answer, re.IGNORECASE))
            for number in group
        }
        if len(set(polarities.values())) > 1:
            for number in group:
                flags[number].add("possible_conflict")
    return tuple(
        replace(record, review_flags=tuple(sorted(flags[number])))
        for number, record in enumerate(records)
    )


def _segments(text: str, start: int):
    """Return source-aligned spans, preferring FAQ and sentence boundaries."""
    boundaries = [0]
    boundaries.extend(match.start() for match in _INLINE_QUESTION.finditer(text) if match.start())
    boundaries.append(len(text))
    for left, right in pairwise(boundaries):
        part = text[left:right]
        if len(part) <= 512:
            yield start + left, start + right
            continue
        sentence_starts = [0]
        sentence_starts.extend(match.end() for match in _BREAK.finditer(part))
        sentence_starts.append(len(part))
        cursor = 0
        for end in sentence_starts[1:]:
            if end - cursor > 512 and cursor < end:
                while end - cursor > 512:
                    cut = part.rfind(" ", cursor, cursor + 512)
                    if cut <= cursor:
                        cut = cursor + 512
                    yield start + left + cursor, start + left + cut
                    cursor = cut
            if end - cursor >= 384:
                yield start + left + cursor, start + left + end
                cursor = end
        if cursor < len(part):
            yield start + left + cursor, start + right


class EvidenceIndex:
    """Rank original source lines using their article title and local heading."""

    def __init__(self, corpus: Corpus, documents: Mapping[str, str]):
        if Corpus.build(documents).snapshot != corpus.snapshot:
            raise ValueError("evidence index documents do not match corpus snapshot")
        self.snapshot = corpus.snapshot
        chunks = []
        title_terms = []
        heading_terms = []
        token_rows = []
        sources = {
            name: unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))
            for name, raw in documents.items()
        }
        self.sources = sources
        visible_sources = {name: redact_sensitive_source(source)
                           for name, source in sources.items()}
        for name, source in sorted(sources.items()):
            visible = visible_sources[name]
            revision = digest(source)
            title = heading = ""
            lines = list(_LINE.finditer(source))
            table_rows = {
                number: (lines[number - 1].start(), lines[number + 1].end())
                for number in range(1, len(lines) - 1)
                if lines[number].group().strip().startswith("?")
                and lines[number - 1].group().strip()
                and lines[number + 1].group().strip()
            }
            table_neighbors = {
                neighbor
                for number in table_rows
                for neighbor in (number - 1, number + 1)
            }
            for line_number, match in enumerate(lines):
                if line_number in table_neighbors and line_number not in table_rows:
                    continue
                line = match.group().strip()
                if not line:
                    continue
                if source[match.start():match.end()] != visible[match.start():match.end()]:
                    continue
                if line.startswith("# "):
                    title = line.removeprefix("# ")
                    continue
                if line.startswith(("Section:", "Source:", "Article ID")):
                    continue
                if line.casefold().startswith("this article explains "):
                    continue
                intro_question = line.endswith(":") and "?" in line
                if intro_question:
                    heading = line
                if re.match(r"^Section\s+\d+\b", line, re.IGNORECASE):
                    heading = line
                    continue
                if len(line) < 120 and (line.endswith((":", "：", "?", "？")) or re.match(r"(?:Q\d+\.|\d+\))", line)):
                    heading = line
                    if not re.match(r"Q\d+\.", line, re.IGNORECASE) and line.endswith((":", "：", "?", "？")):
                        continue
                before = source[lines[line_number - 1].end() : match.start()] if line_number else ""
                after = source[match.end() : lines[line_number + 1].start()] if line_number + 1 < len(lines) else ""
                if (
                    len(line) < 90
                    and before.count("\n") >= 2
                    and after.count("\n") >= 2
                    and not line.endswith((".", "。", "!", "！", ";", "；"))
                    and not re.search(r"\b(?:is|are|can|cannot|may|must|should|will|does|not)\b", line, re.IGNORECASE)
                ):
                    heading = line
                    continue
                row_start, row_end = table_rows.get(
                    line_number, (match.start(), match.end())
                )
                if (
                    re.match(r"Q\d+\.", line, re.IGNORECASE)
                    and line_number + 1 < len(lines)
                    and not re.match(
                        r"Q\d+\.", lines[line_number + 1].group().strip(), re.IGNORECASE
                    )
                ):
                    row_end = lines[line_number + 1].end()
                if intro_question:
                    row_end = lines[min(line_number + 2, len(lines) - 1)].end()
                for start, end in _segments(source[row_start:row_end], row_start):
                    segment = source[start:end].strip()
                    if (
                        not segment or source[start:end] != visible[start:end]
                        or re.fullmatch(r"Q\d+\.[^\n]*\?", segment, re.IGNORECASE)
                    ):
                        continue
                    absolute_start = start + source[start:end].index(segment)
                    absolute_end = absolute_start + len(segment)
                    context = " ".join(part for part in (title, heading) if part)
                    chunk = Chunk(
                        digest("evidence-line-v1", name, revision, absolute_start, absolute_end),
                        name, revision, absolute_start, absolute_end, segment, context,
                    )
                    chunks.append(chunk)
                    title_terms.append(set(support_tokens(title)) - _STOP)
                    heading_terms.append(set(support_tokens(heading)) - _STOP)
                    token_rows.append(support_tokens(context + " " + segment))
        self.chunks = tuple(chunks)
        self.records = _review_duplicates_and_conflicts([
            _record(chunk, self.snapshot, sources[chunk.document],
                    visible_sources[chunk.document])
            for chunk in self.chunks
        ])
        self._records_by_id = {record.evidence_id: record for record in self.records}
        self._title_terms = title_terms
        self._heading_terms = heading_terms
        self._token_rows = token_rows
        self._model = BM25Okapi(token_rows) if token_rows else None

    def record(self, evidence_id: str) -> EvidenceRecord:
        """Return parsed fields for one exact source-aligned evidence unit."""
        return self._records_by_id[evidence_id]

    def adjacent_records(self, evidence_id: str, limit: int = 1) -> tuple[EvidenceRecord, ...]:
        """Find neighboring indexed units without reopening excluded source lines."""
        if limit < 0:
            raise ValueError("limit must be nonnegative")
        current = self.record(evidence_id)
        same_document = [
            record for record in self.records
            if record.document_id == current.document_id and record.evidence_id != evidence_id
        ]
        return tuple(sorted(
            same_document,
            key=lambda record: (
                min(abs(record.source_span_start - current.source_span_end),
                    abs(current.source_span_start - record.source_span_end)),
                record.source_span_start,
            ),
        )[:limit])

    def search_candidates(self, query: str, k: int | None = None) -> list[Hit]:
        """Return the raw scored pool before article diversification."""
        if k is not None:
            check_k(k)
        words = support_tokens(keyword_query(query))
        if not words or self._model is None:
            return []
        query_terms = set(words) - _STOP
        scores = self._model.get_scores(words)
        ranked = sorted(
            (
                Hit(
                    chunk,
                    float(score)
                    + 1.5 * len(query_terms & title)
                    + 0.75 * len(query_terms & heading)
                    + (5.0 if _is_structured_status_row(chunk.text) else 0.0),
                    "evidence",
                )
                for chunk, title, heading, terms, score in zip(
                    self.chunks, self._title_terms, self._heading_terms,
                    self._token_rows, scores, strict=True,
                )
                if not query_terms.isdisjoint(terms)
            ),
            key=lambda hit: (-hit.score, hit.chunk.id),
        )
        return ranked if k is None else ranked[:k]

    def search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        ranked = self.search_candidates(query)
        selected = []
        seen_documents = set()
        for hit in ranked:
            if hit.chunk.document not in seen_documents:
                selected.append(hit)
                seen_documents.add(hit.chunk.document)
                if len(selected) == k:
                    return selected
        selected_ids = {hit.chunk.id for hit in selected}
        selected.extend(hit for hit in ranked if hit.chunk.id not in selected_ids)
        return selected[:k]
