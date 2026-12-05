"""Bounded parent merging and adjacent original-source context preparation."""

import re
from contextvars import ContextVar
from typing import Protocol

from aegisrag.execution import record
from aegisrag.retrieval.errors import ContextBudgetError
from aegisrag.retrieval.hierarchy import SourceHierarchy
from aegisrag.retrieval.lexical import Chunk, Hit, check_k, digest

_CODE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]{1,4}\d+[A-Za-z0-9-]*|\d+\.\d+)(?![A-Za-z0-9])")


class SelectedIndex(Protocol):
    snapshot: str
    chunks: tuple[Chunk, ...]

    def search(self, query: str, k: int) -> list[Hit]: ...


def _codes(text: str) -> set[str]:
    return {match.group().casefold() for match in _CODE.finditer(text)}


def _compatible(query: str, text: str) -> bool:
    requested = _codes(query)
    found = _codes(text)
    return not (found - requested) if requested else len(found) <= 1


class PreparedEvidenceIndex:
    """Return citable source slices within fixed span and total budgets."""

    def __init__(self, selected: SelectedIndex, hierarchy: SourceHierarchy, *,
                 total_budget: int = 2400, span_budget: int = 800,
                 max_neighbor_gap: int = 160):
        if selected.snapshot != hierarchy.snapshot:
            raise ValueError("context source snapshot mismatch")
        if {chunk.id for chunk in selected.chunks} != set(hierarchy.leaves):
            raise ValueError("context source leaf identity mismatch")
        if not (0 < span_budget <= 800 and span_budget <= total_budget <= 2400
                and 0 <= max_neighbor_gap <= 160):
            raise ValueError("invalid context budget")
        self.snapshot = selected.snapshot
        self.chunks = selected.chunks
        self.selected = selected
        self.hierarchy = hierarchy
        self.total_budget = total_budget
        self.span_budget = span_budget
        self.max_neighbor_gap = max_neighbor_gap
        base_fingerprint = getattr(selected, "manifest", {}).get("fingerprint", self.snapshot)
        self.manifest = {
            "snapshot": self.snapshot, "hierarchy": hierarchy.manifest["fingerprint"],
            "span_budget": span_budget, "total_budget": total_budget,
            "max_neighbor_gap": max_neighbor_gap, "merge_threshold": "2/3",
            "fingerprint": digest("prepared-evidence-v1", base_fingerprint,
                                  hierarchy.manifest["fingerprint"], total_budget,
                                  span_budget, max_neighbor_gap, 2, 3),
        }
        self._last_context: ContextVar[dict | None] = ContextVar("last_context", default=None)

    @property
    def last_context(self) -> dict:
        return self._last_context.get() or {}

    def _source_hit(self, start: int, end: int, hit: Hit, method: str) -> Hit:
        leaf = hit.chunk
        source = self.hierarchy.sources[leaf.document]
        chunk = Chunk(
            digest("prepared-source-v1", self.snapshot, leaf.document,
                   leaf.revision, start, end),
            leaf.document, leaf.revision, start, end, source[start:end], leaf.context,
        )
        return Hit(chunk, hit.score, method)

    def restore_chunk(self, identity: list) -> Chunk | None:
        """Resolve a saved prepared span only within the current validated hierarchy."""
        key, document, revision, start, end = identity
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end or end - start > self.span_budget
                or key != digest("prepared-source-v1", self.snapshot, document,
                                 revision, start, end)):
            return None
        for parent in self.hierarchy.parents.values():
            if (parent.kind == "paragraph" and parent.document == document
                    and parent.revision == revision and parent.start <= start < end <= parent.end):
                leaf = next((self.hierarchy.leaves[c] for c in parent.children
                             if c in self.hierarchy.leaves
                             and start <= self.hierarchy.leaves[c].start
                             < self.hierarchy.leaves[c].end <= end), None)
                if leaf is not None:
                    return self._source_hit(start, end, Hit(leaf, 0.0, "stored_source"),
                                            "stored_source").chunk
        return None

    def _neighbor(self, query: str, hit: Hit, siblings: tuple[str, ...]) -> Hit | None:
        leaf = hit.chunk
        others = [self.hierarchy.leaves[key] for key in siblings if key != leaf.id]
        others.sort(key=lambda other: (
            max(other.start - leaf.end, leaf.start - other.end, 0), other.start,
        ))
        for other in others:
            gap = max(other.start - leaf.end, leaf.start - other.end, 0)
            if gap > self.max_neighbor_gap:
                break
            start, end = min(leaf.start, other.start), max(leaf.end, other.end)
            source = self.hierarchy.sources[leaf.document]
            if end - start <= self.span_budget and _compatible(query, source[start:end]):
                return self._source_hit(start, end, hit, "neighbor_context")
        return None

    def search(self, query: str, k: int) -> list[Hit]:
        check_k(k)
        if k > 4:
            raise ValueError("prepared evidence width exceeds frozen limit")
        selected = self.selected.search(query, k)
        if any(hit.chunk.id not in self.hierarchy.leaves for hit in selected):
            raise ValueError("selected evidence is outside source hierarchy")
        unique = list({hit.chunk.id: hit for hit in selected}.values())
        grouped: dict[str, set[str]] = {}
        for hit in unique:
            grouped.setdefault(self.hierarchy.leaf_parent[hit.chunk.id], set()).add(hit.chunk.id)
        prepared = []
        consumed: set[str] = set()
        used = 0
        for hit in unique:
            leaf = hit.chunk
            if leaf.id in consumed:
                continue
            parent = self.hierarchy.parent_of_leaf(leaf.id)
            siblings = parent.children
            group = grouped[parent.id]
            replacement = None
            if (len(group) >= 2 and 3 * len(group) >= 2 * len(siblings)
                    and len(parent.text) <= self.span_budget
                    and _compatible(query, parent.text)):
                replacement = self._source_hit(parent.start, parent.end, hit, "parent_merge")
            elif len(group) == 1:
                replacement = self._neighbor(query, hit, siblings)
            if replacement and used + len(replacement.chunk.text) <= self.total_budget:
                chosen = replacement
                if replacement.method == "parent_merge":
                    consumed.update(group)
            else:
                chosen = hit
            if (len(chosen.chunk.text) > self.span_budget
                    or used + len(chosen.chunk.text) > self.total_budget):
                raise ContextBudgetError("prepared evidence budget exceeded")
            prepared.append(chosen)
            consumed.add(leaf.id)
            used += len(chosen.chunk.text)
        outcome = {"requested": "source_context", "actual": "source_context",
                   "selected": [hit.chunk.id for hit in selected],
                   "prepared": [{"chunk_id": hit.chunk.id, "document": hit.chunk.document,
                                 "start": hit.chunk.start, "end": hit.chunk.end,
                                 "method": hit.method} for hit in prepared],
                   "used_chars": used}
        self._last_context.set(outcome)
        record("context", **outcome)
        return prepared
