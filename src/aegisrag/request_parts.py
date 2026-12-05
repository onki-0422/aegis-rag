"""Separate search wording from character ranges in the current user turn."""

import re
from dataclasses import dataclass
from itertools import pairwise

_CONDITION_PREFIX = re.compile(r"^(?:(?:if|unless)\b|如果|假如|倘若|除非)", re.IGNORECASE)


@dataclass(frozen=True)
class RequestedPart:
    utterance: str
    span: tuple[int, int] | None
    lookup: str

    def __post_init__(self):
        if not self.utterance or not self.lookup.strip():
            raise ValueError("empty request or lookup")
        if self.span is not None:
            start, end = self.span
            if not 0 <= start < end <= len(self.utterance):
                raise ValueError("invalid user request span")

    @classmethod
    def whole(cls, question: str):
        return cls(question, (0, len(question)), question)

    @property
    def wording(self) -> str:
        if self.span is None:
            return ""
        start, end = self.span
        return self.utterance[start:end]

    def attribution(self) -> dict:
        position = {"start": self.span[0], "end": self.span[1]} if self.span is not None else None
        return {"question": self.wording, "request_span": position}


def _partition(question: str, quotes: list[str], lookups: list[str]) -> tuple[RequestedPart, ...]:
    # A model may leave separators between verbatim clauses. Keep even those
    # characters in the ranges. A missing word, reordered clause or paraphrase
    # invalidates the partition, including when it drops only a short negation.
    separators = " \t\n\r,;?!，；。？！"
    cursor = 0
    starts = []
    for quote in quotes:
        start = question.find(quote, cursor)
        if start < 0 or question[cursor:start].strip(separators) or not quote.strip(separators):
            return ()
        starts.append(start if starts else 0)
        cursor = start + len(quote)
    if question[cursor:].strip(separators):
        return ()
    return tuple(RequestedPart(question, (start, end), lookup) for start, end, lookup in
                 zip(starts, [*starts[1:], len(question)], lookups, strict=True))


def clause_ends(question: str) -> tuple[int, ...]:
    """Offer punctuation boundaries, leaving the decision to split a request to the planner."""
    ends = []
    start = 0
    for mark in re.finditer(r"[,，;；。？！?!]+[ \t]*", question):
        end = mark.end()
        if end == len(question) or not question[start:mark.start()].strip():
            continue
        if (question[mark.start() - 1:mark.start()].isdigit() and mark.group() == ","
                and question[end:end + 1].isdigit()):
            continue
        ends.append(end)
        start = end
    return (*ends, len(question)) if 1 <= len(ends) <= 3 else ()


def plan_parts(body: dict, question: str) -> tuple[RequestedPart, ...]:
    if "requested_values" in body:
        ends = clause_ends(question)
        values = body["requested_values"]
        if (not ends or {"parts", "facts"} & body.keys() or not isinstance(values, list)
                or len(values) != len(ends) or any(v is not None and
                    (not isinstance(v, str) or not 0 < len(v.strip()) <= 512) for v in values)):
            raise ValueError("invalid requested values")
        cuts = [0]
        lookups = []
        prior_end = 0
        for value, (start, end) in zip(values, pairwise((0, *ends)), strict=True):
            fragment = question[start:end].strip()
            if value is None or (fragment.endswith((",", "，")) and _CONDITION_PREFIX.match(fragment)):
                continue
            if not lookups or value.strip().casefold() != lookups[-1].casefold():
                if lookups:
                    cuts.append(prior_end)
                lookups.append(value.strip())
            prior_end = end
        if not lookups:
            return (RequestedPart.whole(question),)
        cuts.append(len(question))
        return tuple(RequestedPart(question, span, lookup)
                     for span, lookup in zip(pairwise(cuts), lookups, strict=True))
    if "parts" in body:
        parts = body["parts"]
        if ("facts" in body or not isinstance(parts, list) or not 1 <= len(parts) <= 4
                or any(not isinstance(p, dict) or set(p) != {"quote", "lookup"}
                       or any(not isinstance(text, str) or not 0 < len(text.strip()) <= 1024
                              for text in p.values()) for p in parts)):
            raise ValueError("invalid request parts")
        return (_partition(question, [p["quote"] for p in parts], [p["lookup"] for p in parts])
                or (RequestedPart.whole(question),))
    if "facts" not in body:
        return (RequestedPart.whole(question),)
    # Embedded older adapters can assess several private checks for the same
    # request. Their strings have no user attribution unless they bind exactly.
    facts = body["facts"]
    if (not isinstance(facts, list) or not 1 <= len(facts) <= 4
            or any(not isinstance(f, str) or not 0 < len(f.strip()) <= 1024 for f in facts)
            or len(set(facts)) != len(facts)):
        raise ValueError("invalid requested facts")
    return (_partition(question, facts, facts)
            or tuple(RequestedPart(question, None, f) for f in facts))
