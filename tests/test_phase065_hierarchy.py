"""Source parents preserve original spans and exclusion boundaries."""

from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.hierarchy import SourceHierarchy
from aegisrag.retrieval.lexical import Corpus


def test_parent_spans_contain_leaves_without_crossing_excluded_source():
    docs = {
        "guide.md": (
            "# Café guide\r\n\r\nSection: registration\r\n"
            "Q1. When can I enter?\r\nEntry starts at 09:00.\r\n\r\n"
            "https://example.test/?api_key=private-example\r\n\r\n"
            "Section: return\r\n1) Return the pass at the desk.\r\n"
            "2) Keep the receipt.\r\n"
        ),
        "table.md": "# Equipment\n\nModel A\n??\nAvailable after inspection.\n",
    }
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    hierarchy = SourceHierarchy(evidence, docs)
    hierarchy.validate()
    assert len(hierarchy.leaf_parent) == len(evidence.chunks)
    for leaf in evidence.chunks:
        parent = hierarchy.parent_of_leaf(leaf.id)
        assert parent.kind == "paragraph"
        assert parent.start <= leaf.start < leaf.end <= parent.end
        assert parent.text == hierarchy.sources[leaf.document][parent.start:parent.end]
        assert "api_key=" not in parent.text
        assert hierarchy.parents[parent.parent_id].kind == "section"
    roots = [node for node in hierarchy.parents.values()
             if node.document == "guide.md" and node.kind == "document"]
    assert len(roots) >= 2
    assert all("api_key=" not in node.text for node in roots)
    assert hierarchy.manifest["leaf_count"] == len(evidence.chunks)


def test_parent_hierarchy_rejects_source_version_mismatch():
    docs = {"guide.md": "# Guide\n\nRegistration closes at 17:00.\n"}
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    try:
        SourceHierarchy(evidence, {"guide.md": "# Guide\n\nRegistration closes at 18:00.\n"})
    except ValueError as exc:
        assert "source" in str(exc)
    else:
        raise AssertionError("changed source accepted")
    try:
        SourceHierarchy(evidence, docs, expected_fingerprint="old-derived-index")
    except ValueError as exc:
        assert "rebuild explicitly" in str(exc)
    else:
        raise AssertionError("changed hierarchy identity accepted")
