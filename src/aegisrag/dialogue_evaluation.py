"""Score recorded HTTP dialogue outcomes against a frozen source-linked contract."""

import hashlib
import json
import math
from pathlib import Path

from aegisrag.dialogue_contract import load_dialogue_suite


def _slice_matches(text, start, end, quote):
    return (isinstance(text, str) and type(start) is int and type(end) is int
            and 0 <= start < end <= len(text) and text[start:end] == quote)


def turn_failures(row, question, documents, call_limit):
    failures = []
    reply = row.get("response") or {}
    request = row.get("request", {})
    if row.get("http_status") != 200 or row.get("capture_error") or row.get("stream_error"):
        failures.append("transport")
    if reply.get("status") not in {"answered", "abstained"} or not reply.get("message"):
        failures.append("application outcome")
    if request.get("question") != question or not request.get("session_id"):
        failures.append("user turn")
    studio = row["interface"] == "studio"
    version = reply.get("version_id" if studio else "snapshot")
    if (version is not None and version != row["source_version"]) or not row["source_version"]:
        failures.append("source version")
    if not studio and reply.get("session_id") != request.get("session_id"):
        failures.append("response session")
    events = row.get("events", [])
    if (not row.get("trace_id") or not events
            or studio and any(e.get("trace_id") != row["trace_id"] for e in events)):
        failures.append("trace identity")
    calls = row.get("model_calls")
    elapsed = row.get("elapsed_ms")
    if (not isinstance(calls, list) or len(calls) > call_limit or type(elapsed) not in (int, float)
            or not math.isfinite(elapsed) or elapsed < 0):
        failures.append("resource observation")
    sources = reply.get("sources", [])
    if reply.get("status") == "answered" and (not sources or not version):
        failures.append("answer without evidence")
    for source in sources:
        if not _slice_matches(documents.get(source.get("document")), source.get("start"),
                              source.get("end"), source.get("claim")):
            failures.append("source offset")
            break
    coverage = reply.get("evidence_coverage")
    if coverage is not None:
        if coverage.get("user_question") != question:
            failures.append("coverage utterance")
        for fact in coverage.get("facts", []):
            span = fact.get("request_span")
            if span is None and fact.get("question") == "":
                continue
            if not isinstance(span, dict) or not _slice_matches(question, span.get("start"), span.get("end"),
                                                               fact.get("question")):
                failures.append("question attribution")
                break
    return failures


def _review_item(key, statement, reviews):
    item = reviews.get(key, {})
    return {"key": key, "statement": statement, "passed": item.get("passed"), "reason": item.get("reason", "")}


def _case_report(interface, case_id, dialogue, goal, rows, documents, budget, reviews):
    script = [(phase, i, q) for phase, turns in (("setup", dialogue.setup_turns), ("scored", dialogue.turns))
              for i, q in enumerate(turns, 1)]
    if [(r["phase"], r["turn"]) for r in rows] != [(phase, i) for phase, i, _ in script]:
        raise ValueError(f"incomplete or reordered transcript for {interface}/{case_id}")
    turns = []
    failures = []
    prefix = f"{interface}/{case_id}"
    for row, (phase, number, question) in zip(rows, script, strict=True):
        errors = turn_failures(row, question, documents, budget["generations"])
        failures.extend(f"{phase}/{number}: {error}" for error in errors)
        reply = row.get("response") or {}
        turns.append({"phase": phase, "turn": number, "question": question, "message": reply.get("message"),
                      "status": reply.get("status"), "reason": reply.get("reason"), "sources": reply.get("sources", []),
                      "coverage": reply.get("evidence_coverage"), "trace_id": row.get("trace_id"),
                      "events": row.get("events", []), "elapsed_ms": row.get("elapsed_ms"),
                      "model_calls": len(row.get("model_calls", []))})
    scored = [turn for turn in turns if turn["phase"] == "scored"]
    terminal = scored[-1]
    if not any(t.status == terminal["status"] and t.reason in (None, terminal["reason"]) for t in goal.allowed_terminal):
        failures.append("terminal outcome")
    checks = []
    for kind in ("required_facts", "forbidden_inferences", "required_communication"):
        for i, requirement in enumerate(getattr(goal, kind), 1):
            check = _review_item(f"{prefix}/{kind}/{i}", requirement.statement, reviews)
            check.update(kind=kind, turn=requirement.turn)
            if kind == "required_facts":
                sources = scored[requirement.turn - 1]["sources"]
                check["expected_sources"] = [s.model_dump() for s in requirement.sources]
                for span in requirement.sources:
                    if not any(s["document"] == span.document and s["start"] <= span.start
                               and s["end"] >= span.end for s in sources):
                        failures.append(f"{kind}/{i}: designated source")
                        break
            checks.append(check)
    checks.append(dict(_review_item(f"{prefix}/goal", goal.goal, reviews), kind="goal"))
    passed = all(c["passed"] is True for c in checks) and not failures
    return {"interface": interface, "case_id": case_id, "passed": passed,
            "failures": failures, "checks": checks, "turns": turns}


def evaluate_capture(directory: Path, fixture: Path, review=None):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    suite = load_dialogue_suite(fixture, manifest["split"])
    inputs = suite.inputs
    if (manifest["status"] != "completed" or manifest["dataset_id"] != inputs.dataset_id
            or manifest["snapshot"] != inputs.snapshot or manifest["manifest_sha256"] != inputs.manifest_sha256
            or set(manifest["cases"]) != set(inputs.dialogues) or len(manifest["cases"]) != len(inputs.dialogues)
            or sorted(manifest["interfaces"]) != ["snapshot", "studio"]):
        raise ValueError("grading requires the complete frozen split on both interfaces")
    files = {i: (directory / f"{i}.jsonl").read_bytes() for i in manifest["interfaces"]}
    binding = {"run_id": manifest["run_id"], "transcript_sha256": {
        i: hashlib.sha256(content).hexdigest() for i, content in files.items()}}
    reviews = {}
    if review is not None:
        if any(review.get(k) != v for k, v in binding.items()):
            raise ValueError("review does not match this capture")
        reviews = review["items"]
        if any(type(r.get("passed")) is not bool or not isinstance(r.get("reason"), str)
               or not r["reason"].strip() for r in reviews.values()):
            raise ValueError("each review item requires a verdict and a reason")
    cases = []
    for interface, content in files.items():
        rows = [json.loads(line) for line in content.splitlines()]
        if any(r["interface"] != interface or r["case_id"] not in inputs.dialogues for r in rows):
            raise ValueError("unexpected transcript identity")
        sessions = set()
        for case_id in manifest["cases"]:
            group = [r for r in rows if r["case_id"] == case_id]
            ids = {r["request"]["session_id"] for r in group}
            versions = {r["source_version"] for r in group}
            if (len(ids) != 1 or sessions & ids or len(versions) != 1
                    or interface == "snapshot" and versions != {inputs.snapshot}):
                raise ValueError("invalid case session or source version")
            sessions.update(ids)
            cases.append(_case_report(interface, case_id, inputs.dialogues[case_id], suite.goals[case_id],
                                      group, inputs.documents, manifest["budget"], reviews))
    keys = [check["key"] for case in cases for check in case["checks"]]
    if review is not None and set(reviews) != set(keys):
        raise ValueError("incomplete or unexpected review obligations")
    template = {**binding, "items": {key: {"passed": None, "reason": ""} for key in keys}}
    return ({"schema_version": 1, "protocol": "whole-dialogue-v1", "manifest": manifest, **binding,
             "reviewed": review is not None, "cases": cases}, template)
