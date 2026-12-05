"""Compare exact catalog reads with the prior workflow on one local model."""

import argparse
import os
import statistics
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx

from aegisrag.catalog_conversation import ATTRIBUTE_DOCUMENT
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.studio_local import create_local_app
from scripts.check_service_dialogue import stream_turn
from scripts.local_http_server import serve
from scripts.local_model_server import local_model_server
from scripts.run_dialogues import _write, observe_model_calls

CASES = (
    ("What is the RAM of Fern?", "Fern\tDesk\tmemory_gb\t24", "24 GB"),
    ("Fern 的 SSD 容量是多少？", "Fern\tDesk\tstorage_gb\t512", "512 GB"),
    ("What is the GPU of Fern?", "Fern\tDesk\tgraphics\tLumen G2", "Lumen G2"),
    ("Marsh 的预装内存是多少？", "Marsh\tStudio\tmemory_gb\t32", "32 GB"),
    ("What is the SSD capacity of Marsh?", "Marsh\tStudio\tstorage_gb\t2000", "2000 GB"),
    ("What are the HDMI ports of Marsh?", "Marsh\tStudio\thdmi\t3", "3"),
)
SOURCE = "\n".join(record for _, record, _ in CASES) + "\n"
PROSE = (
    "The Fern Desk configuration has 24 GB of RAM, a 512 GB SSD and a Lumen G2 GPU.\n"
    "The Marsh Studio configuration has 32 GB of RAM, a 2000 GB SSD and 3 HDMI ports.\n"
)


def measure(client, route, calls, mode, session, question, record, value):
    comparison = (patch("aegisrag.catalog_conversation.read_specification", return_value=None)
                  if mode == "baseline" else nullcontext())
    calls.clear()
    with comparison:
        started = perf_counter()
        turn = stream_turn(client, route, {"schema_version": 1, "session_id": session, "question": question})
        elapsed_ms = round((perf_counter() - started) * 1000, 3)
    kind, result = turn["events"][-1]
    assert kind == "result", turn
    documents = {ATTRIBUTE_DOCUMENT: SOURCE, "guide.txt": PROSE}
    sources = result["sources"]
    exact_sources = bool(sources) and all(
        documents[s["document"]][s["start"]:s["end"]] == s["claim"] for s in sources)
    if mode == "optimized":
        assert not calls and result["reason"] == "catalog_specification" and result["status"] == "answered", turn
        assert value in result["message"] and exact_sources, turn
        assert len(sources) == 1 and sources[0]["document"] == ATTRIBUTE_DOCUMENT and sources[0]["claim"] == record, turn
    return {"elapsed_ms": elapsed_ms, "exact_source_offsets": exact_sources, "expected_value_present":
            value in result["message"], "turn": turn, "calls": calls.copy()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("server", "model", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", default="Vulkan1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    token = "fixture-catalog-performance"
    root = args.out / "studio"
    pairs = []
    modes = ("baseline", "optimized")
    with local_model_server(args.server, args.model, args.device) as (origin, alias, model_token):
        os.environ["AEGISRAG_MODEL_TOKEN"] = model_token
        app = create_local_app(root, token=token, model_server=origin, server_model=alias)
        catalog = KnowledgeCatalog(root / "catalog.sqlite")
        kb = catalog.list_knowledge_bases("local-reader")[0]
        workspace, kb_id = kb["workspace_id"], kb["kb_id"]
        scope = AccessScope("local-reader", workspace, kb_id)
        version = catalog.publish(scope, {ATTRIBUTE_DOCUMENT: SOURCE, "guide.txt": PROSE}).version
        route = f"/v1/workspaces/{workspace}/knowledge-bases/{kb_id}/workflow/turn"
        with (
            serve(app) as base,
            httpx.Client(base_url=base, timeout=120, trust_env=False,
                         headers={"Authorization": f"Bearer {token}"}) as client,
            observe_model_calls() as calls,
        ):
            for mode in modes:
                measure(client, route, calls, mode, f"warmup-{mode}", *CASES[0])
            for idx, case in enumerate(CASES):
                pair = {}
                for mode in (modes if idx % 2 == 0 else modes[::-1]):
                    pair[mode] = measure(client, route, calls, mode, f"pair-{idx}-{mode}", *case)
                pairs.append(pair)
                _write(args.out / "pairs.json", pairs)
    summary = {}
    for mode in modes:
        turns = [pair[mode] for pair in pairs]
        latencies = [turn["elapsed_ms"] for turn in turns]
        summary[mode] = {"calls": sum(len(turn["calls"]) for turn in turns),
                         "median_ms": round(statistics.median(latencies), 3), "max_ms": max(latencies),
                         "status": [turn["turn"]["events"][-1][1]["status"] for turn in turns],
                         "exact_source_offsets": sum(turn["exact_source_offsets"] for turn in turns),
                         "expected_value_present": sum(turn["expected_value_present"] for turn in turns)}
    _write(args.out / "summary.json", {"pairs": len(pairs), "snapshot": version.snapshot,
                                       "model": alias, "device": args.device, **summary})
    assert summary["baseline"]["calls"] > 0
    assert summary["optimized"]["median_ms"] < summary["baseline"]["median_ms"]
    print(summary)


if __name__ == "__main__":
    main()
