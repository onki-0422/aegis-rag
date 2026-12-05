"""Replay frozen user dialogues through the two local product HTTP interfaces."""

import argparse
import hashlib
import json
import os
import secrets
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import httpx

from aegisrag.adapters.resident import ResidentChat
from aegisrag.api import create_app, load_service
from aegisrag.assistant import AssistantRuntime
from aegisrag.diagnostics import code_fingerprint
from aegisrag.dialogue_contract import load_dialogue_inputs
from aegisrag.dialogue_runner import run_dialogues
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.studio_local import create_local_app
from scripts.local_http_server import serve
from scripts.local_model_server import local_model_server

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/phase14/dialogues_v1"


def _write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@contextmanager
def endpoint(interface, inputs, root, origin, alias):
    token = secrets.token_urlsafe(24)
    if interface == "snapshot":
        snapshot = root / "index.json"
        _write(snapshot, {"format": "aegisrag-corpus-v1", "documents": inputs.documents,
                          "snapshot": inputs.snapshot, "size": 512, "overlap": 64})
        service = load_service(snapshot, None, None, None, synthesis=True, model_server=origin, server_model=alias)
        app = create_app(service, diagnostics=True, access_token=token)
        route, version = "/debug/turn", service.snapshot
    else:
        app = create_local_app(root / "studio", token=token, model_server=origin, server_model=alias)
        catalog = KnowledgeCatalog(root / "studio/catalog.sqlite")
        kb = catalog.list_knowledge_bases("local-reader")[0]
        scope = AccessScope("local-reader", kb["workspace_id"], kb["kb_id"])
        published = catalog.publish(scope, inputs.documents)
        if published.version.snapshot != inputs.snapshot:
            raise ValueError("published corpus differs from frozen snapshot")
        route = f"/v1/workspaces/{scope.workspace_id}/knowledge-bases/{scope.kb_id}/workflow/stream"
        version = published.version.id
    with serve(app) as base, httpx.Client(base_url=base, trust_env=False, timeout=120,
                                          headers={"Authorization": "Bearer " + token}) as client:
        yield client, route, version


@contextmanager
def observe_model_calls():
    calls = []
    original = ResidentChat._request

    def observe(self, path, body=None, *, timeout=120):
        raw = original(self, path, body, timeout=timeout)
        if path == "/v1/chat/completions":
            calls.append({"request": body, "response": raw})
        return raw

    # These loopback services are owned by this process and turns run sequentially.
    with patch.object(ResidentChat, "_request", observe):
        yield calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--split", choices=("development", "first_acceptance"), default="development")
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--interface", choices=("both", "snapshot", "studio"), default="both")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--server-executable", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = load_dialogue_inputs(args.fixture, args.split)
    cases = args.cases or list(inputs.dialogues)
    if len(set(cases)) != len(cases) or set(cases) - inputs.dialogues.keys():
        parser.error("case IDs must be unique and belong to the selected split")
    interfaces = ["snapshot", "studio"] if args.interface == "both" else [args.interface]
    manifest = {"schema_version": 1, "run_id": uuid4().hex, "started_utc": datetime.now(UTC).isoformat(),
                "status": "in_progress", "source_code_sha256": code_fingerprint(), "dataset_id": inputs.dataset_id,
                "manifest_sha256": inputs.manifest_sha256, "snapshot": inputs.snapshot, "split": inputs.split,
                "interfaces": interfaces, "cases": cases, "model": args.gguf.stem, "gguf_sha256": _digest(args.gguf),
                "executable_sha256": _digest(args.server_executable), "device": args.device,
                "retrieval": "lexical", "budget": asdict(AssistantRuntime.default_budget)}
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "manifest.json"
    _write(path, manifest)
    try:
        with TemporaryDirectory() as work, local_model_server(
                args.server_executable, args.gguf, args.device) as (origin, alias, token), patch.dict(
                os.environ, {"AEGISRAG_MODEL_TOKEN": token}), observe_model_calls() as calls:
            for interface in interfaces:
                with endpoint(interface, inputs, Path(work), origin, alias) as (client, route, version):
                    run_dialogues(inputs, cases, interface, client, route, version, args.output / f"{interface}.jsonl", calls)
    except Exception:
        manifest["status"] = "failed"
        raise
    else:
        manifest["status"] = "completed"
    finally:
        manifest["finished_utc"] = datetime.now(UTC).isoformat()
        _write(path, manifest)


if __name__ == "__main__":
    main()
