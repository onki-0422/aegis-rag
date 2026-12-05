import json
from copy import deepcopy
from pathlib import Path

import pytest

from aegisrag.dialogue_contract import load_dialogue_inputs
from aegisrag.dialogue_evaluation import evaluate_capture, turn_failures


def test_grade_checks_response_and_source_offsets_beyond_http_success():
    question = "🌿When?"
    response = {"status": "answered", "message": "At dawn.", "sources": [
        {"document": "gate.txt", "start": 0, "end": 8, "claim": "At dawn."}],
        "snapshot": "v", "session_id": "s", "evidence_coverage": {"user_question": question,
        "facts": [{"id": 1, "question": question, "request_span": {"start": 0, "end": 6},
                   "status": "supported", "source_ids": ["chunk"]}]}}
    row = {"interface": "snapshot", "source_version": "v", "http_status": 200, "trace_id": "trace",
           "response": response, "request": {"question": question, "session_id": "s"},
           "events": [{"stage": "planning"}], "model_calls": [{}], "elapsed_ms": 30}
    args = (question, {"gate.txt": "At dawn."}, 6)
    assert turn_failures(row, *args) == []
    bad = deepcopy(row)
    bad["response"]["evidence_coverage"]["facts"][0]["question"] = "At noon?"
    assert "question attribution" in turn_failures(bad, *args)
    response["sources"][0]["start"] = 1
    response["status"] = "error"
    assert {"application outcome", "source offset"} <= set(turn_failures(row, *args))


def test_grade_requires_complete_transcripts_and_review_bound_to_exact_bytes(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "phase14" / "dialogues_v1"
    inputs = load_dialogue_inputs(fixture, "development")
    manifest = {"run_id": "neutral", "split": inputs.split, "status": "completed", "budget": {"generations": 6},
                "dataset_id": inputs.dataset_id, "snapshot": inputs.snapshot, "manifest_sha256": inputs.manifest_sha256,
                "interfaces": ["studio", "snapshot"], "cases": list(inputs.dialogues)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for interface in manifest["interfaces"]:
        rows = []
        for case, dialogue in inputs.dialogues.items():
            for phase, turns in (("setup", dialogue.setup_turns), ("scored", dialogue.turns)):
                for n, q in enumerate(turns, 1):
                    rows.append({"interface": interface, "case_id": case, "phase": phase, "turn": n,
                                 "request": {"question": q, "session_id": case}, "source_version": inputs.snapshot,
                                 "http_status": 503, "events": [], "model_calls": [], "elapsed_ms": 1})
        path = tmp_path / f"{interface}.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    report, review = evaluate_capture(tmp_path, fixture)
    assert not report["reviewed"] and not any(c["passed"] for c in report["cases"])
    for key in review["items"]:
        review["items"][key] = {"passed": True, "reason": "Synthetic review for binding test."}
    reviewed, _ = evaluate_capture(tmp_path, fixture, review)
    assert not any(c["passed"] for c in reviewed["cases"])
    with path.open("a", encoding="utf-8") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="does not match"):
        evaluate_capture(tmp_path, fixture, review)
    path.write_text("\n".join(map(json.dumps, rows[:-1])), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        evaluate_capture(tmp_path, fixture)
