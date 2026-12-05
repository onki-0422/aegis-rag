import hashlib
import json
import shutil
from pathlib import Path

import pytest

from aegisrag.benchmark_contract import DatasetError
from aegisrag.dialogue_contract import load_dialogue_inputs, load_dialogue_suite
from aegisrag.knowledge import AccessScope, KnowledgeCatalog

FIXTURE = Path(__file__).parent / "fixtures" / "phase14" / "dialogues_v1"


def test_runner_can_build_snapshot_without_references_or_other_split(tmp_path):
    shutil.copy(FIXTURE / "manifest.json", tmp_path)
    split = tmp_path / "development"
    split.mkdir()
    for name in ("documents.json", "dialogues.json"):
        shutil.copy(FIXTURE / "development" / name, split)
    inputs = load_dialogue_inputs(tmp_path, "development")
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Dialogue corpus")
    scope = AccessScope("reader", workspace, kb)
    catalog.publish(scope, inputs.documents)
    assert catalog.current(scope).snapshot == inputs.snapshot
    assert all(dialogue.turns for dialogue in inputs.dialogues.values())
    with pytest.raises(DatasetError):
        load_dialogue_suite(tmp_path, "development")


def test_frozen_dialogues_resolve_every_goal_and_source_span():
    development = load_dialogue_suite(FIXTURE, "development")
    acceptance = load_dialogue_suite(FIXTURE, "first_acceptance")
    assert development.inputs.manifest_sha256 == acceptance.inputs.manifest_sha256 == (
        "f41dad1f738e09804b2311784f6d8238295bf54a57ea47fd474260661d9c1087")
    assert development.inputs.snapshot != acceptance.inputs.snapshot
    questions = {q for d in development.inputs.dialogues.values() for q in (*d.setup_turns, *d.turns)}
    for suite in (development, acceptance):
        assert suite.goals.keys() == suite.inputs.dialogues.keys()
        for goal in suite.goals.values():
            for fact in goal.required_facts:
                for span in fact.sources:
                    assert suite.inputs.documents[span.document][span.start:span.end] == span.quote
    assert all(q not in questions for d in acceptance.inputs.dialogues.values() for q in (*d.setup_turns, *d.turns))


def test_hash_and_source_offsets_are_checked_independently(tmp_path):
    shutil.copytree(FIXTURE, tmp_path, dirs_exist_ok=True)
    refs = tmp_path / "development" / "references.json"
    goals = json.loads(refs.read_text(encoding="utf-8"))
    next(iter(goals.values()))["required_facts"][0]["sources"][0]["start"] += 1
    refs.write_text(json.dumps(goals), encoding="utf-8")
    with pytest.raises(DatasetError, match="hash"):
        load_dialogue_suite(tmp_path, "development")
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["splits"]["development"]["references_sha256"] = hashlib.sha256(refs.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match="source span"):
        load_dialogue_suite(tmp_path, "development")
