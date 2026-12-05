"""Run paired evidence-protocol experiments through authenticated Studio HTTP."""
import argparse
import os
import secrets
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import httpx

from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.model_io import COVERAGE_GRAMMAR
from aegisrag.studio_local import create_local_app
from scripts.check_service_dialogue import stream_turn
from scripts.local_http_server import serve
from scripts.local_model_server import local_model_server
from scripts.run_dialogues import _write, observe_model_calls

DOCS = {"bells.txt": "The copper bell is stored in the west cabinet.",
        "keys.txt": "Visitors collect the brass key at the north counter.",
        "cards.txt": "The workshop card expires after nine days."}
CASES = [("Where is the copper bell stored?", "west cabinet"),
         ("Where do visitors collect the brass key?", "north counter"),
         ("When does the workshop card expire?", "nine days"),
         ("How much does the copper bell weigh?", None)]


def summarize(runs):
    summary = {}
    for mode in ("old", "new"):
        rows = [r for r in runs if r["mode"] == mode and not r["warmup"]]
        calls = [call for r in rows for call in r["calls"]]
        coverage = [c for c in calls if "absent ::=" in c["grammar"] or "row ::=" in c["grammar"]]
        summary[mode] = {
            "requests": len(rows), "correct": sum(r["correct"] for r in rows),
            "median_seconds": round(median(r["elapsed_s"] for r in rows), 3),
            "model_calls": len(calls), "coverage_calls": len(coverage),
            "coverage_output_tokens": sum(c["timings"]["predicted_n"] for c in coverage),
            "total_output_tokens": sum(c["timings"]["predicted_n"] for c in calls),
            "prefill_ms": round(sum(c["timings"]["prompt_ms"] for c in calls), 3),
            "decode_ms": round(sum(c["timings"]["predicted_ms"] for c in calls), 3),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "server", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--suite", choices=["development", "transfer"], default="development")
    args = parser.parse_args()
    cases = CASES
    docs = DOCS
    if args.suite == "transfer":
        docs = {"locker.txt": "The indigo locker is in the south hall.",
                "key.txt": "The indigo locker opens with a triangular key.",
                "desk-a.txt": "The coral desk closes at six.",
                "desk-b.txt": "The coral desk closes at eight."}
        cases = [("Where is the indigo locker?", "south hall"),
                 ("What kind of key opens it?", "triangular"),
                 ("When does the coral desk close?", "conflict"),
                 ("墨色印章存放在哪里？", "西侧抽屉")]
    args.out.mkdir(parents=True, exist_ok=False)
    token = secrets.token_urlsafe(24)
    runs = []
    with local_model_server(args.server, args.model, "Vulkan1") as (origin, alias, key), patch.dict(
        os.environ, {"AEGISRAG_MODEL_TOKEN": key, "AEGISRAG_COMPACT_COVERAGE": "1"}
    ):
        app = create_local_app(args.out, token=token, model_server=origin, server_model=alias)
        catalog = KnowledgeCatalog(args.out / "catalog.sqlite")
        row = catalog.list_knowledge_bases("local-reader")[0]
        scope = AccessScope("local-reader", row["workspace_id"], row["kb_id"])
        catalog.publish(scope, docs)
        route = f"/v1/workspaces/{scope.workspace_id}/knowledge-bases/{scope.kb_id}/workflow/turn"
        with serve(app) as base, httpx.Client(base_url=base, headers={"Authorization": "Bearer " + token},
                                              trust_env=False, timeout=120) as client, observe_model_calls() as calls:
            for i, (q, expected) in enumerate([cases[0], *cases]):
                if args.suite == "transfer" and i == 4:
                    docs = {"seal.txt": "墨色印章收在西侧抽屉。领取前请登记，归还时请核对编号。"}
                    catalog.publish(scope, docs)
                for mode in (("old", "new") if i % 2 else ("new", "old")):
                    calls.clear()
                    control = patch("aegisrag.adapters.resident.compact_coverage",
                                    side_effect=lambda p, fn: fn(p, COVERAGE_GRAMMAR, 512))
                    session = 1 if args.suite == "transfer" and i == 2 else i
                    with control if mode == "old" else nullcontext():
                        start = perf_counter()
                        turn = stream_turn(client, route, {"schema_version": 1, "question": q,
                                                           "session_id": f"{mode}-{session}"})
                        elapsed = perf_counter() - start
                    kind, result = turn["events"][-1]
                    assert kind == "result"
                    cited = result["sources"]
                    correct = (result["status"] == "abstained" and not cited if expected is None else
                               result["status"] == "answered" and expected in result["message"].lower()
                               and any(expected in s["claim"].lower() for s in cited))
                    if expected == "conflict":
                        message = result["message"].lower()
                        correct = (result["status"] == "answered" and len(cited) == 2
                                   and "six" in message and "eight" in message
                                   and any(term in message for term in ("conflict", "disagree", "inconsistent",
                                                                        "contradict", "unclear")))
                    assert all(docs[s["document"]][s["start"]:s["end"]] == s["claim"] for s in cited)
                    metrics = [{"timings": c["response"]["timings"], "content": c["response"]["choices"][0]["message"]["content"],
                                "grammar": c["request"]["grammar"]} for c in calls]
                    runs.append({"warmup": i == 0, "question": q, "expected": expected, "mode": mode,
                                 "elapsed_s": elapsed, "correct": correct, "response": result, "calls": metrics})
                    _write(args.out / "results.json", runs)


    _write(args.out / "summary.json", summarize(runs))


if __name__ == "__main__":
    main()
