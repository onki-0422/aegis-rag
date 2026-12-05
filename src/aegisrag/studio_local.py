"""Start a persistent loopback Studio with key-free synthetic onboarding."""

import argparse
import errno
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from uuid import uuid4

import uvicorn

from aegisrag.adapters.llama_cpp import LocalChat
from aegisrag.adapters.resident import ResidentChat
from aegisrag.assistant import AssistantRuntime
from aegisrag.benchmark import run_benchmark
from aegisrag.benchmark_contract import load_dataset
from aegisrag.benchmark_store import BenchmarkRegistry
from aegisrag.contracts import AnswerResult
from aegisrag.conversation_store import ConversationStore
from aegisrag.grounded import GroundedGenerator
from aegisrag.intent import DecisionEngine, KnowledgeFirstIntentProvider
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.order_conversation import OrderConversation
from aegisrag.retrieval.hybrid import LocalE5Encoder
from aegisrag.service_orders import Order, OrderStore
from aegisrag.studio_api import create_catalog_app
from aegisrag.synthesis import CitedSynthesis
from aegisrag.trace_store import TraceStore
from aegisrag.workflow import MockOrderStore, SupportWorkflow

_NAMES = ("Synthetic shop", "University helpdesk", "Neutral benchmark")
_DATASET = Path(__file__).with_name("studio_fixture")
_REPORT_FILES = ("manifest.json", "summary.json", "rows.jsonl", "traces.jsonl",
                 "rows.csv", "summary.md")


@contextmanager
def bundled_dataset():
    """Expose the frozen neutral fixture packaged beside this module."""
    yield _DATASET


class _MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def _register_sample(root: Path, registry: BenchmarkRegistry, scope: AccessScope) -> None:
    report_path = root / "benchmark-development"
    recovered_path = root / "benchmark-development-recovered"
    files = [report_path / name for name in _REPORT_FILES]
    if recovered_path.exists() or (report_path.exists() and
                                   not all(p.is_file() and p.stat().st_size for p in files)):
        report_path = recovered_path
    if not report_path.exists():
        # Keep interrupted writes and publish only after all report files are closed.
        staging = root / f".benchmark-development-{uuid4().hex}"
        with bundled_dataset() as dataset_path:
            run_benchmark(load_dataset(dataset_path), staging, split="development")
        try:
            staging.rename(report_path)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not report_path.is_dir():
                raise

    run_id = json.loads((report_path / "manifest.json").read_text(encoding="utf-8"))["run_id"]
    if registry.read(scope, run_id) is None:
        try:
            registry.register(scope, report_path, kind="measured")
        except sqlite3.IntegrityError:
            if registry.read(scope, run_id) is None:
                raise


def create_local_app(root: Path, *, token: str, principal: str = "local-reader",
                     sample_benchmark: bool = False, model: Path | None = None,
                     executable: Path | None = None, device: str | None = None,
                     embedding_model_dir: Path | None = None, model_server: str | None = None,
                     server_model: str | None = None, sample_orders: bool = False):
    """Build/reopen a local app; the bearer is held only in process memory."""
    if not isinstance(token, str) or len(token) < 16 or any(ord(c) < 33 for c in token):
        raise ValueError("set a nonempty AEGISRAG_STUDIO_TOKEN of at least 16 characters")
    if not isinstance(principal, str) or not principal.strip():
        raise ValueError("principal is required")
    if model_server is not None or server_model is not None:
        if not model_server or not server_model or any((model, executable, device)):
            raise ValueError("select a single model runtime and provide both resident settings")
        local = ResidentChat(model_server, server_model, os.environ.get("AEGISRAG_MODEL_TOKEN", ""))
    elif any((model, executable, device, embedding_model_dir)) and not all((model, executable, device)):
        raise ValueError("model-backed Studio requires --gguf, --llama-executable and --device")
    else:
        local = LocalChat(executable, model, device) if model else None
    encoder = LocalE5Encoder(embedding_model_dir) if embedding_model_dir else None
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    catalog = KnowledgeCatalog(root / "catalog.sqlite")
    existing = catalog.list_knowledge_bases(principal)
    if existing:
        workspaces = {kb["workspace_id"] for kb in existing}
        if len(workspaces) != 1 or len({kb["name"] for kb in existing}) != len(existing):
            raise ValueError("local Studio has an ambiguous existing workspace")
        workspace = workspaces.pop()
    else:
        workspace = catalog.create_workspace(principal)
    by_name = {kb["name"]: kb["kb_id"] for kb in existing}
    order_kb = "Synthetic order support"
    for name in (*_NAMES, order_kb) if sample_orders else _NAMES:
        if name not in by_name:
            by_name[name] = catalog.create_knowledge_base(principal, workspace, name)
    registry = BenchmarkRegistry(root / "benchmarks.sqlite")
    if sample_benchmark:
        scope = AccessScope(principal, workspace, by_name["Neutral benchmark"])
        _register_sample(root, registry, scope)
    engine = (DecisionEngine(primary=KnowledgeFirstIntentProvider())
              if local else DecisionEngine())
    generator = CitedSynthesis(local) if local else GroundedGenerator(_MissingModel())
    assistant = (AssistantRuntime(generator, store=ConversationStore(root / "conversations.sqlite"))
                 if local else None)
    orders = OrderStore(root / "orders.sqlite") if sample_orders else MockOrderStore([])
    order_chat = None
    if sample_orders:
        order_scope = AccessScope(principal, workspace, by_name[order_kb])
        orders.seed(order_scope, [
            Order("DEMO-41", "pending", date(2026, 3, 17)), Order("DEMO-42", "in_transit", date(2026, 3, 17))])
        catalog.ingest_upload(order_scope, "order-rules.txt", Path(__file__).with_name("order_rules.txt").read_bytes(),
                              "synthetic-order-rules-v1")
        if local:
            order_chat = OrderConversation(order_scope, catalog, orders, local, "order-rules.txt", date(2026, 3, 18))
    workflow = SupportWorkflow(catalog, engine, generator, orders, encoder=encoder,
                               assistant=assistant, order_chat=order_chat)
    return create_catalog_app(catalog, {token: principal}, workflow=workflow,
                              trace_store=TraceStore(root / "traces.sqlite"),
                              benchmark_registry=registry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".uv-cache/studio-local"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--sample-benchmark", action="store_true")
    parser.add_argument("--sample-orders", action="store_true", help="enable the synthetic order support example")
    parser.add_argument("--gguf", type=Path, help="local Qwen ChatML model for cited conversation")
    parser.add_argument("--llama-executable", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--model-server")
    parser.add_argument("--server-model")
    parser.add_argument("--embedding-model-dir", type=Path, help="verified local E5 directory")
    args = parser.parse_args()
    token = os.environ.get("AEGISRAG_STUDIO_TOKEN", "")
    app = create_local_app(args.data_dir, token=token,
                           sample_benchmark=args.sample_benchmark, sample_orders=args.sample_orders, model=args.gguf,
                           executable=args.llama_executable, device=args.device,
                           embedding_model_dir=args.embedding_model_dir, model_server=args.model_server,
                           server_model=args.server_model)
    print(f"Local Studio: http://127.0.0.1:{args.port}/studio", flush=True)
    print("Connect with the token from AEGISRAG_STUDIO_TOKEN; it is not saved.", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
