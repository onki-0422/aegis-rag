"""Fixed neutral functional acceptance via the public local-model HTTP API."""

import argparse
import json
import time
import unicodedata
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from aegisrag.diagnostics import code_fingerprint, sha256

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/phase05/conversation.json"


def normalized(documents):
    return {
        name: unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))
        for name, raw in documents.items()
    }


def check_response(step, response, documents, snapshot):
    """Check nonvacuous source support as well as the expected behavior."""
    checks = {
        "schema": response.get("schema_version") == 1,
        "session": response.get("session_id") == step["session"],
    }
    if step.get("reset"):
        return checks | {"reset": response.get("reset") is True}
    expected = step["expect"]
    sources = response.get("sources", [])
    checks["snapshot"] = response.get("snapshot") == snapshot
    checks["gate_disabled"] = response.get("gate") is None
    for key in ("status", "reason", "retrieval_passes", "generations"):
        if key in expected:
            checks[key] = response.get(key) == expected[key]
    checks["resolved_context"] = all(
        text in (response.get("resolved_query") or "")
        for text in expected.get("resolved_contains", [])
    )
    if expected["status"] == "answered":
        checks["answer"] = expected["contains"] in response.get("message", "")
        checks["source_document"] = bool(sources) and all(
            source["document"] == expected["document"] for source in sources
        )
        checks["reference_in_source"] = any(
            expected["contains"] in source["claim"] for source in sources
        )
        checks["exact_sources"] = bool(sources) and all(
            source["document"] in documents
            and 0 <= source["start"] < source["end"] <= len(documents[source["document"]])
            and source["claim"] == documents[source["document"]][source["start"]:source["end"]]
            and source["claim"] in response.get("message", "")
            and source["claim"] in source["passage"]
            for source in sources
        )
    else:
        checks["no_sources"] = sources == []
    return checks


def run_journeys(post, fixture, snapshot):
    documents = normalized(fixture["documents"])
    records = []
    for step in fixture["steps"]:
        payload = {"schema_version": 1, "session_id": step["session"]}
        route = "/v1/chat/reset" if step.get("reset") else "/v1/chat/turn"
        if not step.get("reset"):
            payload["question"] = step["question"]
            if "budget" in step:
                payload["budget"] = step["budget"]
        started = time.perf_counter()
        response = post(route, payload)
        checks = check_response(step, response, documents, snapshot)
        records.append({
            "id": step["id"], "request": payload, "response": response,
            "checks": checks, "passed": all(checks.values()),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        })
    return records


def http_post(base):
    def post(route, payload):
        request = Request(
            base + route, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urlopen(request, timeout=130) as response:
                return json.load(response)
        except HTTPError as exc:
            return {"http_status": exc.code, "detail": json.load(exc)}
    return post


def main():
    from scripts.compare_phase4 import index_file, local_service

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--llama-executable", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Exclusive output avoids silently replacing evidence from an earlier run.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        model = args.gguf.resolve(strict=True)
        executable = args.llama_executable.resolve(strict=True)
        corpus_dir = args.output.parent / "neutral-corpus"
        corpus_dir.mkdir(exist_ok=True)
        for name, text in fixture["documents"].items():
            (corpus_dir / name).write_text(text, encoding="utf-8", newline="")
        index, corpus, _ = index_file(corpus_dir)
        manifest = {
            "kind": "manifest", "fixture_sha256": sha256(FIXTURE),
            "snapshot": corpus.snapshot, "code_fingerprint": code_fingerprint(),
            "model_sha256": sha256(model), "executable_sha256": sha256(executable),
            "device": "Vulkan1", "jev": False, "rerank": False, "verify_claims": False,
        }
        output.write(json.dumps(manifest, ensure_ascii=False) + "\n")
        output.flush()
        with local_service(index, executable, model) as client:
            records = run_journeys(http_post(client.base_url), fixture, corpus.snapshot)
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            failed = [key for key, passed in record["checks"].items() if not passed]
            print(f"{record['id']}: {'PASS' if record['passed'] else failed}", flush=True)
        if not all(record["passed"] for record in records):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
