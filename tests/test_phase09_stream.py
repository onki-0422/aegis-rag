import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient

from aegisrag.contracts import AnswerResult
from aegisrag.grounded import GroundedGenerator
from aegisrag.intent import DecisionEngine, IntentDecision
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.studio_api import create_catalog_app
from aegisrag.trace_store import TraceStore
from aegisrag.workflow import MockOrderStore, SupportWorkflow


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


def _fixture(tmp_path, *, provider=None, orders=None):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    workspace = catalog.create_workspace("reader")
    kb = catalog.create_knowledge_base("reader", workspace, "Guide")
    scope = AccessScope("reader", workspace, kb)
    catalog.ingest_upload(scope, "guide.md", b"Lantern uses a blue cable.\n", "upload")
    workflow = SupportWorkflow(catalog, DecisionEngine(primary=provider),
                               GroundedGenerator(MissingModel()), orders or MockOrderStore([]))
    trace_path = tmp_path / "traces.sqlite"
    store = TraceStore(trace_path)
    app = create_catalog_app(catalog, {"own-token": "reader", "other-token": "other"},
                             workflow=workflow, trace_store=store)
    root = f"/v1/workspaces/{workspace}/knowledge-bases/{kb}"
    return catalog, store, app, root, trace_path


def _events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [(kind.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
            for kind, data in (block.split("\n", 1) for block in response.text.strip().split("\n\n"))]


@pytest.mark.loopback_socketpair
def test_stream_persists_exact_trace_and_reload_after_new_app(tmp_path):
    catalog, _, app, root, trace_path = _fixture(tmp_path)
    client = TestClient(app)
    own = {"Authorization": "Bearer own-token"}
    response = client.post(f"{root}/workflow/stream", headers=own,
                           json={"schema_version": 1, "session_id": "session-a",
                                 "question": "What cable does the lantern use?"})
    streamed = _events(response)
    trace_id = streamed[0][1]["trace_id"]
    assert streamed[0][0] == "trace"
    assert streamed[-1][0] == "result" and streamed[-1][1]["status"] == "answered"
    live_events = [payload for kind, payload in streamed if kind == "span"]
    assert live_events and all(event["trace_id"] == trace_id for event in live_events)
    assert "private" not in json.dumps(live_events)
    reopened = create_catalog_app(KnowledgeCatalog(catalog.path), {"own-token": "reader"},
                                  trace_store=TraceStore(trace_path))
    saved = TestClient(reopened).get(f"{root}/traces/{trace_id}", headers=own)
    assert saved.status_code == 200
    assert saved.json()["status"] == "finished"
    assert saved.json()["events"] == live_events
    assert saved.json()["trace_id"] == trace_id


@pytest.mark.loopback_socketpair
def test_provider_and_order_failures_survive_reload_without_secrets(tmp_path):
    class FailingProvider:
        provider_id = "fixture-v1"

        def classify(self, request, *, deadline):
            raise RuntimeError("private-provider-secret")

    class FailingOrders:
        def lookup(self, request, order_id):
            raise OSError("private-order-secret")

    _, _, app, root, _ = _fixture(tmp_path, provider=FailingProvider(), orders=FailingOrders())
    client = TestClient(app)
    own = {"Authorization": "Bearer own-token"}
    for question, order_id in [("What cable does the lantern use?", None),
                               ("Where is my order status?", "ORD-1001")]:
        body = {"schema_version": 1, "session_id": "session-a", "question": question}
        if order_id:
            body["order_id"] = order_id
        streamed = _events(client.post(f"{root}/workflow/stream", headers=own, json=body))
        trace_id = streamed[0][1]["trace_id"]
        saved = client.get(f"{root}/traces/{trace_id}", headers=own)
        assert saved.status_code == 200 and saved.json()["status"] == "finished"
        assert any(event["status"] == "failed" for event in saved.json()["events"])
        assert "private-" not in saved.text


@pytest.mark.loopback_socketpair
def test_trace_scope_and_auth_denial_precede_stream_or_fetch(tmp_path):
    catalog, store, app, root, _ = _fixture(tmp_path)
    client = TestClient(app)
    request = {"schema_version": 1, "session_id": "session-a", "question": "Hi"}
    assert client.post(f"{root}/workflow/stream", json=request).status_code == 401
    assert client.post(f"{root}/workflow/stream", headers={"Authorization": "Bearer other-token"},
                       json=request).status_code == 404
    assert store.count() == 0
    own = {"Authorization": "Bearer own-token"}
    streamed = _events(client.post(f"{root}/workflow/stream", headers=own, json=request))
    trace_id = streamed[0][1]["trace_id"]
    other_workspace = catalog.create_workspace("reader")
    other_kb = catalog.create_knowledge_base("reader", other_workspace, "Other")
    other_root = f"/v1/workspaces/{other_workspace}/knowledge-bases/{other_kb}"
    assert client.get(f"{other_root}/traces/{trace_id}", headers=own).status_code == 404
    assert client.get(f"{root}/traces/{trace_id}",
                      headers={"Authorization": "Bearer other-token"}).status_code == 404
    assert client.get(f"{root}/traces/{trace_id}").status_code == 401


@pytest.mark.loopback_socketpair
def test_sse_sends_actual_provider_start_before_provider_finishes(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    class SlowProvider:
        provider_id = "slow-fixture-v1"

        def classify(self, request, *, deadline):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("fixture wait expired")
            return IntentDecision(1, "knowledge_qa")

    _, _, app, root, _ = _fixture(tmp_path, provider=SlowProvider())
    request_body = json.dumps({"schema_version": 1, "session_id": "session-a",
                               "question": "What cable does the lantern use?"}).encode()

    async def probe():
        provider_start_sent = asyncio.Event()
        sent = []
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": request_body, "more_body": False}
            await asyncio.sleep(10)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if (message["type"] == "http.response.body"
                    and b'"stage":"decision.provider","status":"started"'
                    in message.get("body", b"")):
                provider_start_sent.set()

        path = f"{root}/workflow/stream"
        asgi_scope = {"type": "http", "asgi": {"version": "3.0"},
                      "http_version": "1.1", "method": "POST", "scheme": "http",
                      "path": path, "raw_path": path.encode(), "query_string": b"",
                      "root_path": "", "headers": [(b"authorization", b"Bearer own-token"),
                                                   (b"content-type", b"application/json")],
                      "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
        task = asyncio.create_task(app(asgi_scope, receive, send))
        try:
            await asyncio.wait_for(provider_start_sent.wait(), 4)
            assert entered.is_set() and not release.is_set()
        finally:
            release.set()
        await asyncio.wait_for(task, 5)
        assert any(message["type"] == "http.response.body" and not message["more_body"]
                   for message in sent)

    asyncio.run(probe())


@pytest.mark.loopback_socketpair
def test_trace_quota_refuses_new_work_without_erasing_history(tmp_path):
    _, store, app, root, _ = _fixture(tmp_path)
    parts = root.split("/")
    scope = AccessScope("reader", parts[3], parts[5])
    for index in range(100):
        store.create(scope, f"{index:032x}")
    client = TestClient(app)
    response = client.post(f"{root}/workflow/stream",
                           headers={"Authorization": "Bearer own-token"},
                           json={"schema_version": 1, "session_id": "session-a",
                                 "question": "Hi"})
    assert response.status_code == 507 and store.count() == 100
