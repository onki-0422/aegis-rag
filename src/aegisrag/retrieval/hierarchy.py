"""Validated original-source parents for source-aligned evidence leaves."""

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise

from aegisrag.retrieval.evidence import EvidenceIndex, redact_sensitive_source
from aegisrag.retrieval.lexical import digest

_SECTION = re.compile(r"(?m)^(?:#{1,6}[ \t]|Section:|Source:|Article ID)")
_PARAGRAPH = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True)
class ParentSpan:
    id: str
    kind: str
    document: str
    revision: str
    snapshot: str
    start: int
    end: int
    text: str
    parent_id: str | None
    children: tuple[str, ...] = ()


def _normalize(raw: str) -> str:
    return unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))


def _safe_regions(source: str, visible: str) -> tuple[tuple[int, int], ...]:
    regions = []
    cursor = offset = 0
    for line in source.splitlines(keepends=True):
        end = offset + len(line)
        if source[offset:end] != visible[offset:end]:
            if offset > cursor:
                regions.append((cursor, offset))
            cursor = end
        offset = end
    if cursor < len(source):
        regions.append((cursor, len(source)))
    return tuple((start, end) for start, end in regions if source[start:end].strip())


def _partitions(source: str, start: int, end: int, pattern: re.Pattern) -> tuple[tuple[int, int], ...]:
    boundaries = {start, end}
    boundaries.update(start + match.start() for match in pattern.finditer(source[start:end]))
    ordered = sorted(boundaries)
    return tuple((left, right) for left, right in pairwise(ordered)
                 if source[left:right].strip())


class SourceHierarchy:
    """Map leaves to paragraph, section and safe document spans by exact offsets."""

    def __init__(self, evidence: EvidenceIndex, documents: Mapping[str, str], *,
                 expected_fingerprint: str | None = None):
        self.snapshot = evidence.snapshot
        self.sources = {name: _normalize(raw) for name, raw in documents.items()}
        if self.sources != evidence.sources:
            raise ValueError("source documents do not match evidence snapshot")
        self.leaves = {chunk.id: chunk for chunk in evidence.chunks}
        self.parents: dict[str, ParentSpan] = {}
        self.leaf_parent: dict[str, str] = {}
        self.blocked: dict[str, tuple[tuple[int, int], ...]] = {}
        children: dict[str, set[str]] = {}

        def add(kind: str, leaf, start: int, end: int,
                parent_id: str | None) -> ParentSpan:
            identity = digest("source-parent-v1", self.snapshot, kind, leaf.document,
                              leaf.revision, start, end)
            node = ParentSpan(identity, kind, leaf.document, leaf.revision,
                              self.snapshot, start, end,
                              self.sources[leaf.document][start:end], parent_id)
            previous = self.parents.setdefault(identity, node)
            if previous.parent_id != parent_id:
                raise ValueError("source parent has inconsistent ancestry")
            if parent_id:
                children.setdefault(parent_id, set()).add(identity)
            return previous

        for name, source in sorted(self.sources.items()):
            visible = redact_sensitive_source(source)
            regions = _safe_regions(source, visible)
            self.blocked[name] = tuple(
                (match.start(), match.end())
                for match in re.finditer(r"[^\n]+", source)
                if source[match.start():match.end()] != visible[match.start():match.end()]
            )
            for leaf in (chunk for chunk in evidence.chunks if chunk.document == name):
                region = next(((start, end) for start, end in regions
                               if start <= leaf.start and leaf.end <= end), None)
                if region is None:
                    raise ValueError("evidence leaf crosses excluded source boundary")
                root = add("document", leaf, *region, None)
                section_range = next(
                    ((start, end) for start, end in _partitions(source, *region, _SECTION)
                     if start <= leaf.start and leaf.end <= end), region,
                )
                section = add("section", leaf, *section_range, root.id)
                paragraph_range = next(
                    ((start, end) for start, end in _partitions(source, *section_range, _PARAGRAPH)
                     if start <= leaf.start and leaf.end <= end), section_range,
                )
                paragraph = add("paragraph", leaf, *paragraph_range, section.id)
                children.setdefault(paragraph.id, set()).add(leaf.id)
                self.leaf_parent[leaf.id] = paragraph.id
        self.parents = {
            key: replace(node, children=tuple(sorted(children.get(key, ()))))
            for key, node in self.parents.items()
        }
        fingerprint = digest(
            "source-hierarchy-v1", self.snapshot,
            [(key, node.kind, node.document, node.revision, node.start, node.end,
              node.parent_id, node.children)
             for key, node in sorted(self.parents.items())],
            sorted(self.leaf_parent.items()),
        )
        if expected_fingerprint is not None and expected_fingerprint != fingerprint:
            raise ValueError("source hierarchy identity mismatch; rebuild explicitly")
        self.manifest = {"snapshot": self.snapshot, "version": "source-hierarchy-v1",
                         "parent_count": len(self.parents), "leaf_count": len(self.leaves),
                         "fingerprint": fingerprint}
        self.validate()

    def parent_of_leaf(self, leaf_id: str) -> ParentSpan:
        return self.parents[self.leaf_parent[leaf_id]]

    def validate(self) -> None:
        if set(self.leaf_parent) != set(self.leaves):
            raise ValueError("source hierarchy is missing a leaf")
        for node in self.parents.values():
            source = self.sources[node.document]
            if (node.snapshot != self.snapshot or node.text != source[node.start:node.end]
                    or node.start >= node.end):
                raise ValueError("parent span is not an exact source slice")
            if any(node.start < end and start < node.end
                   for start, end in self.blocked[node.document]):
                raise ValueError("parent span crosses excluded source")
            if node.parent_id:
                parent = self.parents[node.parent_id]
                if (parent.document != node.document or parent.revision != node.revision
                        or parent.start > node.start or node.end > parent.end):
                    raise ValueError("source parent containment mismatch")
            for child_id in node.children:
                if child_id in self.parents:
                    if self.parents[child_id].parent_id != node.id:
                        raise ValueError("source child parent mismatch")
                elif child_id in self.leaves:
                    if self.leaf_parent[child_id] != node.id:
                        raise ValueError("evidence leaf parent mismatch")
                else:
                    raise ValueError("unknown source child")
        for leaf_id, parent_id in self.leaf_parent.items():
            leaf = self.leaves[leaf_id]
            parent = self.parents[parent_id]
            if (leaf.document != parent.document or leaf.revision != parent.revision
                    or not parent.start <= leaf.start < leaf.end <= parent.end
                    or leaf.text != self.sources[leaf.document][leaf.start:leaf.end]):
                raise ValueError("evidence leaf is not contained in original source")
