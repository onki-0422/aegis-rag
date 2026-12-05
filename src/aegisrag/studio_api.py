"""Bounded local upload and inspection API for the workspace catalog."""

from __future__ import annotations

import asyncio
import hashlib
import json
import queue
import secrets
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse

from aegisrag.benchmark_store import BenchmarkRegistry, IncompatibleRuns
from aegisrag.catalog_conversation import ATTRIBUTE_DOCUMENT
from aegisrag.intent import DecisionEngine, DecisionInput
from aegisrag.knowledge import AccessScope, KnowledgeCatalog, KnowledgeUnavailable
from aegisrag.trace_store import TraceCapacityError, TraceStore
from aegisrag.tracing import TraceBuffer, capture_trace

if TYPE_CHECKING:
    from aegisrag.workflow import SupportWorkflow

_MAX_UPLOAD_BYTES = 256 * 1024


def create_catalog_app(catalog: KnowledgeCatalog, tokens: dict[str, str], *,
                       workflow: SupportWorkflow | None = None,
                       trace_store: TraceStore | None = None,
                       benchmark_registry: BenchmarkRegistry | None = None) -> FastAPI:
    """Bind operator-provisioned bearer tokens to principals; callers never set principal."""
    if not tokens or any(not token or not principal for token, principal in tokens.items()):
        raise ValueError("at least one nonempty token and principal is required")
    if workflow is not None and workflow.catalog.path != catalog.path:
        raise ValueError("workflow must use the same catalog")
    app = FastAPI(title="AegisRAG Knowledge Studio", version="0.1.0")

    choices: dict[str, SupportWorkflow] = {}
    if workflow is not None:
        if workflow.engine.primary is not None:
            from aegisrag.workflow import SupportWorkflow

            choices["rules-v1"] = SupportWorkflow(
                catalog, DecisionEngine(), workflow.generator, workflow.orders, encoder=workflow.encoder,
                assistant=workflow.assistant, order_chat=workflow.order_chat)
            choices[workflow.engine.primary.provider_id] = workflow
        else:
            choices["rules-v1"] = workflow

    def principal(request: Request) -> str:
        supplied = request.headers.get("authorization", "")
        found = next((identity for token, identity in tokens.items()
                      if secrets.compare_digest(supplied, "Bearer " + token)), None)
        if found is None:
            raise HTTPException(401, "unauthorized")
        return found

    def scope(request: Request, workspace_id: str, kb_id: str) -> AccessScope:
        return AccessScope(principal(request), workspace_id, kb_id)

    def verified_scope(request: Request, workspace_id: str, kb_id: str) -> AccessScope:
        authorized = scope(request, workspace_id, kb_id)
        try:
            catalog.verify_scope(authorized)
        except KnowledgeUnavailable as exc:
            raise HTTPException(404, str(exc)) from exc
        return authorized

    async def read_upload(request: Request) -> tuple[bytes, str]:
        content = bytearray()
        sha256 = hashlib.sha256()
        async for part in request.stream():
            sha256.update(part)
            if len(content) <= _MAX_UPLOAD_BYTES:
                content.extend(part[:_MAX_UPLOAD_BYTES + 1 - len(content)])
        return bytes(content), sha256.hexdigest()

    async def read_json_body(request: Request, *, detail: str) -> object:
        content = bytearray()
        async for part in request.stream():
            content.extend(part[:4097 - len(content)])
            if len(content) > 4096:
                raise HTTPException(400, detail)
        try:
            return json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(400, detail) from exc

    def mutation_error(exc: ValueError) -> HTTPException:
        if str(exc) == "upload request conflict":
            return HTTPException(409, str(exc))
        return HTTPException(400, "invalid upload request")

    async def workflow_input(request: Request, authorized: AccessScope
                             ) -> tuple[DecisionInput, str | None, SupportWorkflow]:
        body = await read_json_body(request, detail="invalid workflow request")
        if (not isinstance(body, dict)
                or not {"schema_version", "session_id", "question"} <= set(body)
                or set(body) - {"schema_version", "session_id", "question", "order_id",
                                "provider_id"}
                or type(body["schema_version"]) is not int or body["schema_version"] != 1
                or not isinstance(body["session_id"], str)
                or not 1 <= len(body["session_id"].strip()) <= 128
                or any(ord(char) < 32 for char in body["session_id"])
                or not isinstance(body["question"], str)
                or not 1 <= len(body["question"].strip()) <= 512
                or ("order_id" in body and (not isinstance(body["order_id"], str)
                                            or len(body["order_id"]) > 32))
                or ("provider_id" in body and (not isinstance(body["provider_id"], str)
                                               or body["provider_id"] not in choices))):
            raise HTTPException(400, "invalid workflow request")
        try:
            snapshot = catalog.current(authorized).snapshot
        except KnowledgeUnavailable:
            snapshot = "unpublished"
        selected = choices.get(body.get("provider_id")) if "provider_id" in body else workflow
        return DecisionInput(
            authorized.principal, authorized.workspace_id, authorized.kb_id,
            body["session_id"].strip(), body["question"].strip(), snapshot,
        ), body.get("order_id"), selected

    @app.get("/v1/studio/catalog")
    def studio_catalog(request: Request):
        return {"schema_version": 1,
                "knowledge_bases": catalog.list_knowledge_bases(principal(request)),
                "providers": list(choices),
                "default_provider": (workflow.engine.primary.provider_id
                                     if workflow and workflow.engine.primary else "rules-v1")}

    studio_web = Path(__file__).with_name("studio_web")

    @app.get("/studio")
    def studio_page():
        return FileResponse(studio_web / "index.html", media_type="text/html",
                            headers={"Cache-Control": "no-store",
                                     "Content-Security-Policy": "default-src 'none'; "
                                     "style-src 'self'; script-src 'self'; connect-src 'self'; "
                                     "img-src 'self'; base-uri 'none'; form-action 'self'"})

    @app.get("/studio/assets/{asset}")
    def studio_asset(asset: str):
        if asset not in {"app.js", "dialogue_reports.js", "style.css"}:
            raise HTTPException(404, "not found")
        media = "text/css" if asset == "style.css" else "text/javascript"
        return FileResponse(studio_web / asset, media_type=media)

    @app.post("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/documents")
    async def upload(request: Request, workspace_id: str, kb_id: str,
                     name: str, request_id: str):
        authorized = verified_scope(request, workspace_id, kb_id)
        content, content_hash = await read_upload(request)
        try:
            return asdict(catalog.ingest_upload(authorized, name, content, request_id,
                                                content_sha256=content_hash))
        except KnowledgeUnavailable as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise mutation_error(exc) from exc

    @app.put("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/documents/{document_id}")
    async def replace(request: Request, workspace_id: str, kb_id: str,
                      document_id: str, request_id: str):
        authorized = verified_scope(request, workspace_id, kb_id)
        content, content_hash = await read_upload(request)
        try:
            return asdict(catalog.replace_document(authorized, document_id, content, request_id,
                                                   content_sha256=content_hash))
        except KnowledgeUnavailable as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise mutation_error(exc) from exc

    @app.delete("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/documents/{document_id}")
    def delete(request: Request, workspace_id: str, kb_id: str,
               document_id: str, request_id: str):
        try:
            return asdict(catalog.delete_document(scope(request, workspace_id, kb_id),
                                                  document_id, request_id))
        except KnowledgeUnavailable as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise mutation_error(exc) from exc

    @app.get("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/jobs/{job_id}")
    def job(request: Request, workspace_id: str, kb_id: str, job_id: str):
        try:
            return asdict(catalog.inspect_upload_job(scope(request, workspace_id, kb_id), job_id))
        except KnowledgeUnavailable as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/search")
    async def search(request: Request, workspace_id: str, kb_id: str):
        authorized = verified_scope(request, workspace_id, kb_id)
        body = await read_json_body(request, detail="invalid search request")
        if (not isinstance(body, dict) or set(body) != {"query"}
                or not isinstance(body["query"], str)
                or not 1 <= len(body["query"].strip()) <= 512):
            raise HTTPException(400, "invalid search request")
        try:
            result = catalog.search(authorized, body["query"].strip())
        except KnowledgeUnavailable as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"version_id": result.version.id, "snapshot": result.version.snapshot,
                "strategy": result.manifest["strategy"],
                "hits": [{"document": hit.chunk.document, "chunk_id": hit.chunk.id,
                          "start": hit.chunk.start, "end": hit.chunk.end,
                          "text": hit.chunk.text, "context": hit.chunk.context,
                          "score": hit.score, "method": hit.method}
                         for hit in result.hits]}

    if workflow is not None:
        @app.post("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/workflow/reset")
        async def workflow_reset(request: Request, workspace_id: str, kb_id: str):
            authorized = verified_scope(request, workspace_id, kb_id)
            body = await read_json_body(request, detail="invalid reset request")
            if (not isinstance(body, dict) or set(body) != {"schema_version", "session_id"}
                    or type(body["schema_version"]) is not int or body["schema_version"] != 1
                    or not isinstance(body["session_id"], str)
                    or not 1 <= len(body["session_id"].strip()) <= 128):
                raise HTTPException(400, "invalid reset request")
            if workflow.order_chat and workflow.order_chat.scope == authorized:
                try:
                    await asyncio.to_thread(workflow.order_chat.store.reset_selection, authorized, body["session_id"].strip())
                except sqlite3.Error as exc:
                    raise HTTPException(503, "order session unavailable") from exc
            if workflow.assistant is not None:
                try:
                    version = catalog.current(authorized)
                except KnowledgeUnavailable:
                    version = None
                if version is not None:
                    try:
                        key = (authorized.principal, workspace_id, kb_id, version.id, body["session_id"].strip())
                        await asyncio.to_thread(workflow.assistant.reset, key)
                        if ATTRIBUTE_DOCUMENT in version.document_ids:
                            await asyncio.to_thread(workflow.assistant.reset, (*key, "catalog"))
                    except sqlite3.Error as exc:
                        raise HTTPException(503, "conversation storage temporarily unavailable") from exc
            return {"schema_version": 1, "reset": True}

        @app.post("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/workflow/turn")
        async def workflow_turn(request: Request, workspace_id: str, kb_id: str):
            authorized = verified_scope(request, workspace_id, kb_id)
            decision_input, order_id, selected = await workflow_input(request, authorized)
            try:
                result = await asyncio.to_thread(selected.run, decision_input, order_id=order_id)
            except KnowledgeUnavailable as exc:
                raise HTTPException(404, str(exc)) from exc
            return result.to_wire()

        if trace_store is not None:
            @app.post("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/workflow/stream")
            async def workflow_stream(request: Request, workspace_id: str, kb_id: str):
                authorized = verified_scope(request, workspace_id, kb_id)
                decision_input, order_id, selected = await workflow_input(request, authorized)
                updates: queue.Queue[tuple[str, dict] | None] = queue.Queue()

                def observed(event: dict) -> None:
                    trace_store.append(trace.trace_id, event)
                    updates.put(("span", event))

                trace = TraceBuffer(on_event=observed)
                try:
                    trace_store.create(authorized, trace.trace_id)
                except TraceCapacityError as exc:
                    raise HTTPException(507, "trace capacity exhausted") from exc

                def execute() -> None:
                    terminal: tuple[str, dict]
                    status = "finished"
                    try:
                        with capture_trace(trace):
                            result = selected.run(decision_input, order_id=order_id)
                        terminal = ("result", result.to_wire())
                    except Exception:  # noqa: BLE001 - never stream raw provider/storage faults
                        status = "failed"
                        terminal = ("error", {"code": "workflow_failed"})
                    try:
                        trace_store.finish(trace.trace_id, status, truncated=trace.truncated)
                    except Exception:  # noqa: BLE001 - no false success if persistence fails
                        terminal = ("error", {"code": "trace_store_failed"})
                    updates.put(terminal)
                    updates.put(None)

                async def body():
                    def encode(kind: str, payload: dict) -> str:
                        return (f"event: {kind}\n" + "data: "
                                + json.dumps(payload, separators=(",", ":")) + "\n\n")

                    yield encode("trace", {"schema_version": 1, "trace_id": trace.trace_id})
                    threading.Thread(target=execute, daemon=True).start()
                    while True:
                        item = await asyncio.to_thread(updates.get)
                        if item is None:
                            break
                        yield encode(*item)

                return StreamingResponse(body(), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-store",
                                                  "X-Accel-Buffering": "no"})

    if trace_store is not None:
        @app.get("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/traces/{trace_id}")
        def trace_get(request: Request, workspace_id: str, kb_id: str, trace_id: str):
            authorized = verified_scope(request, workspace_id, kb_id)
            found = trace_store.read(authorized, trace_id)
            if found is None:
                raise HTTPException(404, "not found")
            return found

    if benchmark_registry is not None:
        @app.get("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/benchmarks")
        def benchmark_history(request: Request, workspace_id: str, kb_id: str):
            authorized = verified_scope(request, workspace_id, kb_id)
            return {"schema_version": 1, "runs": benchmark_registry.list(authorized)}

        @app.get("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/benchmarks/compare")
        def benchmark_compare(request: Request, workspace_id: str, kb_id: str,
                              left_id: str, right_id: str):
            authorized = verified_scope(request, workspace_id, kb_id)
            try:
                return benchmark_registry.compare(authorized, left_id, right_id)
            except IncompatibleRuns as exc:
                raise HTTPException(409, "benchmark configurations differ") from exc
            except LookupError as exc:
                raise HTTPException(404, "not found") from exc

        @app.get("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/benchmarks/{run_id}/export")
        def benchmark_export(request: Request, workspace_id: str, kb_id: str,
                             run_id: str, format: str):
            authorized = verified_scope(request, workspace_id, kb_id)
            try:
                content, media_type = benchmark_registry.export(authorized, run_id, format)
            except LookupError as exc:
                raise HTTPException(404, "not found") from exc
            except ValueError as exc:
                raise HTTPException(400, "invalid export format") from exc
            return Response(content, media_type=media_type,
                            headers={"Cache-Control": "no-store"})

        @app.get("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/benchmarks/{run_id}")
        def benchmark_detail(request: Request, workspace_id: str, kb_id: str, run_id: str):
            authorized = verified_scope(request, workspace_id, kb_id)
            found = benchmark_registry.read(authorized, run_id)
            if found is None:
                raise HTTPException(404, "not found")
            return found

    @app.get("/v1/workspaces/{workspace_id}/knowledge-bases/{kb_id}/documents/{document_id}")
    def document(request: Request, workspace_id: str, kb_id: str, document_id: str):
        try:
            return catalog.inspect_document(scope(request, workspace_id, kb_id), document_id)
        except KnowledgeUnavailable as exc:
            raise HTTPException(404, str(exc)) from exc

    return app
