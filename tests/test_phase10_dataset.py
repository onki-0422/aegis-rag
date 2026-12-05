import json
import shutil
from pathlib import Path

import pytest

from aegisrag.benchmark_contract import DatasetError, load_dataset
from aegisrag.knowledge import AccessScope, KnowledgeCatalog

FIXTURE = Path(__file__).parent / "fixtures" / "phase10" / "benchmark_v1"


def test_frozen_dataset_has_valid_splits_provenance_and_exact_source_support(tmp_path):
    dataset = load_dataset(FIXTURE)
    assert dataset.manifest["license"] == "MIT"
    assert dataset.manifest["review"]["reviewer_kind"] == "agent"
    assert len(dataset.cases) == 24
    assert {case["split"] for case in dataset.cases} == {"development", "validation"}
    assert {case["intent"] for case in dataset.cases} == {
        "knowledge_qa", "order_status", "small_talk", "human_escalation", "unknown"}
    assert len(dataset.documents) == 3
    assert "cases.jsonl" not in dataset.documents
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Neutral fixture")
    scope = AccessScope("reader", workspace, kb)
    catalog.publish(scope, dataset.documents)
    assert catalog.current(scope).snapshot == dataset.manifest["snapshot"]
    for case in dataset.cases:
        if case.get("support"):
            ref = case["support"]
            assert dataset.documents[ref["document"]][ref["start"]:ref["end"]] == ref["quote"]


def test_dataset_rejects_changed_source_or_reference_labels(tmp_path):
    copied = tmp_path / "fixture"
    shutil.copytree(FIXTURE, copied)
    source = copied / "corpus" / "archive.md"
    source.write_text(source.read_text(encoding="utf-8").replace("14 days", "21 days"),
                      encoding="utf-8")
    with pytest.raises(DatasetError, match="hash"):
        load_dataset(copied)

    copied = tmp_path / "fixture-2"
    shutil.copytree(FIXTURE, copied)
    cases = copied / "cases.jsonl"
    lines = cases.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["intent"] = "unknown"
    lines[0] = json.dumps(first)
    cases.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="hash"):
        load_dataset(copied)


def test_dataset_rejects_reference_file_in_index_root(tmp_path):
    copied = tmp_path / "fixture"
    shutil.copytree(FIXTURE, copied)
    manifest = json.loads((copied / "manifest.json").read_text(encoding="utf-8"))
    manifest["cases_path"] = "corpus/archive.md"
    (copied / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match="reference"):
        load_dataset(copied)


def test_dataset_rejects_changed_rubric(tmp_path):
    copied = tmp_path / "fixture"
    shutil.copytree(FIXTURE, copied)
    rubric = copied / "rubric.md"
    rubric.write_text(rubric.read_text(encoding="utf-8") + "Changed.\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="hash"):
        load_dataset(copied)
