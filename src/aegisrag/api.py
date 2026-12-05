"""Session-scoped FastAPI service backed by the local support chain."""

import argparse
import hashlib
import json
import os
import secrets
import sqlite3
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

from aegisrag.adapters.llama_cpp import LocalChat
from aegisrag.adapters.resident import ResidentChat
from aegisrag.assistant import AssistantRuntime
from aegisrag.contracts import Budget
from aegisrag.conversation import ConversationService
from aegisrag.conversation_store import ConversationStore
from aegisrag.dialogue import DialogueProfile
from aegisrag.grounded import GroundedGenerator
from aegisrag.retrieval.context import PreparedEvidenceIndex
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.hierarchy import SourceHierarchy
from aegisrag.retrieval.hybrid import HybridEvidenceIndex, LocalE5Encoder
from aegisrag.retrieval.lexical import Corpus
from aegisrag.retrieval.model_rerank import CrossEncoderEvidenceIndex, LocalMMARCOScorer
from aegisrag.retrieval.rerank import CandidateRerankIndex
from aegisrag.semantic_support import SourceAlignmentCatalog, SourceBoundGenerator
from aegisrag.support import SupportChain
from aegisrag.synthesis import CitedSynthesis
from aegisrag.verification import VerifyingGenerator

NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _integer_version(value):
    if type(value) is not int:
        raise ValueError("schema_version must be an integer")
    return value


SchemaVersion = Annotated[Literal[1], BeforeValidator(_integer_version)]


class BudgetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: int = Field(strict=True, ge=0)
    retrievals: int = Field(strict=True, ge=0)
    generations: int = Field(strict=True, ge=0)


class TurnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: SchemaVersion
    session_id: NonemptyText
    question: NonemptyText
    budget: BudgetInput | None = None


class ResetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: SchemaVersion
    session_id: NonemptyText


class TaskInput(ResetInput):
    action: Literal["resolved", "continue", "new_topic"]


def create_app(service: ConversationService, *, access_token: str | None = None,
               diagnostics: bool = False) -> FastAPI:
    app = FastAPI(title="AegisRAG", version="0.1.0")

    @app.exception_handler(sqlite3.Error)
    async def storage_unavailable(request: Request, exc: sqlite3.Error):
        return JSONResponse({"detail": "storage temporarily unavailable"}, status_code=503)

    if access_token:
        @app.middleware("http")
        async def authorize(request: Request, call_next):
            supplied = request.headers.get("authorization", "")
            if not secrets.compare_digest(supplied.encode(), ("Bearer " + access_token).encode()):
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
            return await call_next(request)

    @app.get("/health/ready")
    def ready():
        return {"ready": True, "snapshot": service.snapshot,
                "inference_checked": False}

    def perform(body: TurnInput):
        budget = Budget(**body.budget.model_dump()) if body.budget is not None else None
        conversation = service.turn(body.session_id, body.question, budget=budget)
        response = conversation.response
        payload = {
            "schema_version": 1,
            "session_id": body.session_id,
            "snapshot": service.snapshot,
            "resolved_query": conversation.resolved_query,
            "status": response.result.status,
            "message": response.message,
            "reason": response.result.reason,
            "sources": [asdict(source) for source in response.sources],
            "retrieval_passes": response.retrieval_passes,
            "generations": response.generations,
            "gate": asdict(response.gate) if response.gate is not None else None,
            **response.context_wire(),
        }
        return payload, conversation.dialogue

    @app.post("/v1/chat/turn")
    def turn(body: TurnInput) -> dict:
        return perform(body)[0]

    @app.post("/v1/chat/task")
    def task(body: TaskInput) -> dict:
        return {"schema_version": 1, "session_id": body.session_id,
                "dialogue": service.feedback(body.session_id, body.action)}

    @app.post("/v1/chat/reset")
    def reset(body: ResetInput) -> dict:
        service.reset(body.session_id)
        return {
            "schema_version": 1,
            "session_id": body.session_id,
            "reset": True,
        }

    if diagnostics:
        from aegisrag.execution import events, instrument, manifest, record, safe

        instrument(service)

        @app.get("/debug/manifest")
        def debug_manifest():
            return manifest(service)

        @app.post("/debug/turn")
        def debug_turn(body: TurnInput):
            observed = []
            token = events.set(observed)
            try:
                response, dialogue = perform(body)
                record("outcome", status=response["status"], reason=response["reason"],
                       sources=response["sources"], resolved_query=response["resolved_query"],
                       retrieval_passes=response["retrieval_passes"],
                       generations=response["generations"])
                return safe({"schema_version": 1, "kind": "completed_request_replay",
                             "trace_id": secrets.token_hex(16),
                             "response": response, "events": observed, "dialogue": dialogue})
            finally:
                events.reset(token)

    return app


def load_service(
    index: Path, executable: Path | None, model: Path | None, device: str | None, *,
    use_jev: bool = False, use_reranker: bool = False,
    verify_claims: bool = False,
    dialogue_profile: Path | None = None,
    retrieval_strategy: Literal["lexical", "hybrid", "hybrid_rerank"] = "lexical",
    embedding_model_dir: Path | None = None,
    cross_encoder_model_dir: Path | None = None,
    rerank_fallback: bool = False,
    source_context: bool = False,
    source_alignment: Path | None = None,
    synthesis: bool = False,
    model_server: str | None = None, server_model: str | None = None,
    conversation_db: Path | None = None,
) -> ConversationService:
    if conversation_db is not None and (not synthesis or use_jev):
        raise ValueError("durable conversation requires the local synthesis runtime")
    data = json.loads(index.read_text(encoding="utf-8"))
    if data.get("format") != "aegisrag-corpus-v1":
        raise ValueError("unknown snapshot format")
    started = perf_counter()
    corpus = Corpus.build(data["documents"], data["size"], data["overlap"])
    preparation = [{"stage": "normalization_chunking", "kind": "startup_observation",
                    "elapsed_ms": (perf_counter() - started) * 1000,
                    "documents": len(data["documents"]), "chunks": len(corpus.chunks)}]
    if corpus.snapshot != data["snapshot"]:
        raise ValueError("snapshot integrity check failed")
    gate = None
    if use_jev:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise ValueError("TYPESAFE_API_KEY is required for live Jev mode")
        from aegisrag.adapters.jev import JevEvidenceGate

        gate = JevEvidenceGate()
    started = perf_counter()
    evidence_index = EvidenceIndex(corpus, data["documents"])
    preparation.append({"stage": "evidence_index", "kind": "startup_observation",
                        "elapsed_ms": (perf_counter() - started) * 1000,
                        "chunks": len(evidence_index.chunks)})
    if retrieval_strategy in {"hybrid", "hybrid_rerank"}:
        if embedding_model_dir is None:
            raise ValueError("hybrid retrieval requires --embedding-model-dir")
        if use_reranker:
            raise ValueError("legacy rule reranking cannot be combined with hybrid retrieval")
        started = perf_counter()
        encoder = LocalE5Encoder(embedding_model_dir)
        retrieval_index = HybridEvidenceIndex(
            evidence_index, encoder, model_revision=encoder.revision,
            model_sha256=encoder.weight_sha256, dimension=encoder.dimension,
        )
        preparation.append({"stage": "hybrid_index", "kind": "startup_observation",
                            "elapsed_ms": (perf_counter() - started) * 1000,
                            "chunks": len(retrieval_index.chunks),
                            "fingerprint": retrieval_index.manifest["fingerprint"]})
        if retrieval_strategy == "hybrid_rerank":
            if cross_encoder_model_dir is None:
                raise ValueError("hybrid_rerank requires --cross-encoder-model-dir")
            started = perf_counter()
            scorer = LocalMMARCOScorer(cross_encoder_model_dir)
            retrieval_index = CrossEncoderEvidenceIndex(
                retrieval_index, scorer, allow_fallback=rerank_fallback,
            )
            preparation.append({"stage": "cross_encoder", "kind": "startup_observation",
                                "elapsed_ms": (perf_counter() - started) * 1000,
                                "fingerprint": retrieval_index.manifest["fingerprint"]})
        elif cross_encoder_model_dir is not None or rerank_fallback:
            raise ValueError("Cross-Encoder options require hybrid_rerank")
    elif retrieval_strategy == "lexical":
        if embedding_model_dir is not None or cross_encoder_model_dir is not None or rerank_fallback:
            raise ValueError("model retrieval options require hybrid retrieval")
        retrieval_index = (
            CandidateRerankIndex(evidence_index) if use_reranker else evidence_index
        )
    else:
        raise ValueError("unsupported retrieval strategy")
    if source_context:
        if use_reranker:
            raise ValueError("legacy rule reranking cannot use source context")
        started = perf_counter()
        hierarchy = SourceHierarchy(evidence_index, data["documents"])
        retrieval_index = PreparedEvidenceIndex(retrieval_index, hierarchy)
        preparation.append({"stage": "source_hierarchy", "kind": "startup_observation",
                            "elapsed_ms": (perf_counter() - started) * 1000,
                            "parent_count": len(hierarchy.parents),
                            "fingerprint": retrieval_index.manifest["fingerprint"]})
    if source_alignment is not None and verify_claims:
        raise ValueError("source alignment and legacy claim verification cannot be combined")
    if model_server is not None or server_model is not None:
        if not synthesis or not model_server or not server_model or any((model, device, executable)):
            raise ValueError("resident synthesis requires only --model-server and --server-model")
        local_model = ResidentChat(model_server, server_model, os.environ.get("AEGISRAG_MODEL_TOKEN", ""))
    else:
        if not all((model, device, executable)):
            raise ValueError("local completion requires --gguf, --device and --llama-executable")
        local_model = LocalChat(executable, model, device)
    if synthesis:
        if source_alignment is not None or verify_claims:
            raise ValueError("synthesis uses its own source verification")
        grounded = CitedSynthesis(local_model)
    elif source_alignment is None:
        grounded = GroundedGenerator(local_model)
    else:
        started = perf_counter()
        sidecar_bytes = source_alignment.read_bytes()
        catalog = SourceAlignmentCatalog.from_dict(json.loads(sidecar_bytes), evidence_index)
        grounded = GroundedGenerator(SourceBoundGenerator(catalog, local_model),
                                     semantic_selection=True)
        preparation.append({"stage": "source_alignment", "kind": "startup_observation",
                            "elapsed_ms": (perf_counter() - started) * 1000,
                            "entries": len(catalog.entries),
                            "sha256": hashlib.sha256(sidecar_bytes).hexdigest()})
    generator = VerifyingGenerator(grounded) if verify_claims else grounded
    service = ConversationService(
        SupportChain(
            indexes={retrieval_strategy: retrieval_index},
            generator=generator,
            gate=gate,
            strategy=retrieval_strategy,
            k=4,
        ),
        profile=DialogueProfile.from_dict(json.loads(dialogue_profile.read_text(encoding="utf-8")),
                                        data["documents"]) if dialogue_profile else None,
        assistant=(AssistantRuntime(grounded, store=ConversationStore(conversation_db)
                                    if conversation_db else None)
                   if synthesis and gate is None else None),
    )
    service.preparation = preparation
    return service


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve a local AegisRAG policy snapshot")
    parser.add_argument("index", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--llama-executable", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--model-server", help="loopback llama-server origin for synthesis")
    parser.add_argument("--server-model", help="expected resident model ID")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--diagnostics", action="store_true", help="enable restricted debug replay")
    parser.add_argument("--dialogue-profile", type=Path, help="optional source-backed clarification profile")
    parser.add_argument("--jev", action="store_true", help="enable paid TypeSafe Jev gate")
    parser.add_argument("--rerank", action="store_true", help="enable local candidate reranking")
    parser.add_argument("--retrieval-strategy", choices=("lexical", "hybrid", "hybrid-rerank"),
                        default="lexical", help="optional actual chat retrieval strategy")
    parser.add_argument("--embedding-model-dir", type=Path,
                        help="verified local E5 model directory for hybrid retrieval")
    parser.add_argument("--cross-encoder-model-dir", type=Path,
                        help="verified local mMARCO model directory for hybrid-rerank")
    parser.add_argument("--rerank-fallback", action="store_true",
                        help="report explicit hybrid fallback on reranker failure")
    parser.add_argument("--source-context", action="store_true",
                        help="opt in to bounded original-source parent and neighbor context")
    parser.add_argument("--source-alignment", type=Path,
                        help="trusted source-bound English wording sidecar for optional support")
    parser.add_argument("--verify-claims", action="store_true", help="enable experimental local claim checks")
    parser.add_argument("--synthesis", action="store_true", help="compose and verify a local cited answer")
    parser.add_argument("--conversation-db", type=Path, help="persist model-backed conversation state")
    args = parser.parse_args(argv)
    access_token = os.environ.get("AEGISRAG_ACCESS_TOKEN")
    if args.host not in ("127.0.0.1", "::1", "localhost") and not access_token:
        parser.error("non-loopback binding requires AEGISRAG_ACCESS_TOKEN and a trusted gateway")
    service = load_service(
        args.index, args.llama_executable, args.gguf, args.device,
        use_jev=args.jev, use_reranker=args.rerank,
        verify_claims=args.verify_claims,
        dialogue_profile=args.dialogue_profile,
        retrieval_strategy=args.retrieval_strategy.replace("-", "_"),
        embedding_model_dir=args.embedding_model_dir,
        cross_encoder_model_dir=args.cross_encoder_model_dir,
        rerank_fallback=args.rerank_fallback,
        source_context=args.source_context,
        source_alignment=args.source_alignment,
        synthesis=args.synthesis,
        model_server=args.model_server, server_model=args.server_model,
        conversation_db=args.conversation_db,
    )
    uvicorn.run(create_app(service, access_token=access_token, diagnostics=args.diagnostics),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
