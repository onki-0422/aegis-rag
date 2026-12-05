import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import pytest
from fastapi.testclient import TestClient

from aegisrag import studio_local
from aegisrag.api import create_app, load_service
from aegisrag.assistant import AssistantRuntime
from aegisrag.conversation_store import ConversationStore, Exchange
from aegisrag.retrieval.context import PreparedEvidenceIndex
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.hierarchy import SourceHierarchy
from aegisrag.retrieval.lexical import Corpus
from aegisrag.synthesis import CitedSynthesis


class ConversationModel:
    def __init__(self):
        self.plans = []

    def complete_turn_plan(self, prompt):
        data = json.loads(prompt.user)
        self.plans.append(data)
        action = "explain" if data["history"] else "answer"
        return json.dumps({"action": action, "queries": [], "clarification": ""})

    def complete_cited_reply(self, prompt):
        data = json.loads(prompt.user)
        return json.dumps({"answer": data["passages"][0]["text"], "sources": [1]})

    def complete_support_verdict(self, prompt):
        return "SUPPORTED"


@pytest.mark.loopback_socketpair
def test_studio_restart_keeps_authorized_history_and_original_sources(tmp_path, monkeypatch):
    models = []

    def model(*args):
        instance = ConversationModel()
        models.append(instance)
        return instance

    monkeypatch.setattr(studio_local, "LocalChat", model)
    token = "synthetic-durable-studio-token"

    def open_client():
        client = TestClient(studio_local.create_local_app(tmp_path, token=token, model=tmp_path,
                           executable=tmp_path, device="fixture"))
        client.headers["Authorization"] = "Bearer " + token
        return client

    client = open_client()
    kb = client.get("/v1/studio/catalog").json()["knowledge_bases"][0]
    root = f"/v1/workspaces/{kb['workspace_id']}/knowledge-bases/{kb['kb_id']}"
    source = "Workshop guests register at the river desk."
    client.post(root + "/documents?name=workshop.txt&request_id=first", content=source.encode())
    body = {"schema_version": 1, "session_id": "same-session", "question": "Where do guests register?"}
    first = client.post(root + "/workflow/turn", json=body)
    assert first.json()["status"] == "answered"
    restarted = open_client()
    reply = restarted.post(root + "/workflow/turn", json={**body, "question": "Explain that simply."})
    assert reply.json()["status"] == "answered"
    assert models[-1].plans[-1]["history"][-1]["question"] == body["question"]
    citation = reply.json()["sources"][0]
    assert source[citation["start"]:citation["end"]] == citation["claim"]
    restarted.post(root + "/workflow/reset", json={"schema_version": 1, "session_id": "same-session"})
    after_reset = open_client()
    after_reset.post(root + "/workflow/turn", json=body)
    assert models[-1].plans[-1]["history"] == []
    with sqlite3.connect(tmp_path / "conversations.sqlite") as db:
        db.execute("""
            CREATE TRIGGER reject_update BEFORE UPDATE ON conversations
            BEGIN SELECT RAISE(ABORT, 'synthetic private storage fault'); END
        """)
    failed = after_reset.post(root + "/workflow/reset", json={
        "schema_version": 1, "session_id": "same-session"})
    assert failed.status_code == 503 and "private" not in failed.text


def fixture_index():
    docs = {"guide.txt": "Evening guests register at the river desk."}
    return EvidenceIndex(Corpus.build(docs), docs)


def test_fresh_python_process_restores_only_committed_canonical_sources(tmp_path):
    path = tmp_path / "conversations.sqlite"
    key, index = ("reader", "kb", "v1", "s"), fixture_index()
    runtime = AssistantRuntime(CitedSynthesis(ConversationModel()), store=ConversationStore(path))
    assert runtime.turn(key, "Where to register?", index).result.status == "answered"
    script = """
import sys
from pathlib import Path
from aegisrag.conversation_store import ConversationStore
from aegisrag.retrieval.evidence import EvidenceIndex
from aegisrag.retrieval.lexical import Corpus
docs = {"guide.txt": "Evening guests register at the river desk."}
index = EvidenceIndex(Corpus.build(docs), docs)
_, turns = ConversationStore(Path(sys.argv[1])).load(("reader", "kb", "v1", "s"), index)
assert len(turns) == 1 and turns[0].question == "Where to register?"
assert turns[0].citations[0].chunk.text == docs["guide.txt"]
print("independent process restored canonical source")
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=15, check=True)
    assert "restored canonical source" in result.stdout


def test_competing_instances_publish_one_complete_turn_without_lost_updates(tmp_path):
    barrier = Barrier(2)
    index = fixture_index()
    path = tmp_path / "conversations.sqlite"

    class ConcurrentModel(ConversationModel):
        def complete_cited_reply(self, prompt):
            barrier.wait(timeout=5)
            return super().complete_cited_reply(prompt)

    runtimes = [AssistantRuntime(CitedSynthesis(ConcurrentModel()), store=ConversationStore(path))
                for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(runtime.turn, ("reader", "kb", "v1", "s"), f"question {i}", index)
                for i, runtime in enumerate(runtimes)]
        replies = [job.result(timeout=10) for job in jobs]
    assert sorted(reply.result.status for reply in replies) == ["answered", "error"]
    conflict = next(reply for reply in replies if reply.result.status == "error")
    assert conflict.result.reason == "conversation_conflict" and not conflict.sources
    _, saved = ConversationStore(path).load(("reader", "kb", "v1", "s"), index)
    assert len(saved) == 1
    assert saved[0].question in {"question 0", "question 1"}


def test_reset_and_eviction_cannot_resurrect_an_in_flight_turn(tmp_path):
    started, release = Event(), Event()
    path = tmp_path / "conversations.sqlite"
    key, index = ("reader", "kb", "v1", "s"), fixture_index()

    class SlowModel(ConversationModel):
        def complete_cited_reply(self, prompt):
            started.set()
            assert release.wait(timeout=5)
            return super().complete_cited_reply(prompt)

    runtime = AssistantRuntime(CitedSynthesis(SlowModel()), store=ConversationStore(path, capacity=1))
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(runtime.turn, key, "Where to register?", index)
        assert started.wait(timeout=5)
        other = ConversationStore(path, capacity=1)
        runtime.reset(key)
        other.load(("other-session",), index)
        release.set()
        reply = job.result(timeout=10)
    assert reply.result.reason == "conversation_conflict"
    _, history = other.load(key, index)
    assert history == ()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM conversations").fetchone()[0] == 1


def test_provider_failure_never_commits_partial_history_and_saved_sources_are_validated(tmp_path):
    path, key, index = tmp_path / "conversations.sqlite", ("reader", "kb", "v1", "s"), fixture_index()
    model = ConversationModel()
    store = ConversationStore(path)
    runtime = AssistantRuntime(CitedSynthesis(model), store=store)
    assert runtime.turn(key, "Where do guests register?", index).result.status == "answered"
    _, before = store.load(key, index)

    class FailedModel(ConversationModel):
        def complete_cited_reply(self, prompt):
            raise ConnectionError("fixture provider unavailable")

    failing = AssistantRuntime(CitedSynthesis(FailedModel()), store=ConversationStore(path))
    assert failing.turn(key, "Explain that.", index).result.status == "error"
    assert store.load(key, index)[1] == before
    with sqlite3.connect(path) as db:
        body = json.loads(db.execute("SELECT exchanges FROM conversations").fetchone()[0])
        body[0]["sources"][0][1] = "foreign.txt"
        db.execute("UPDATE conversations SET exchanges=?", (json.dumps(body),))
    refused = runtime.turn(key, "Explain that.", index)
    assert refused.result.reason == "conversation_unavailable" and not refused.sources


def test_prepared_source_spans_reopen_against_current_hierarchy(tmp_path):
    docs = {"guide.txt": "The pass is blue.\nThe pass is issued at the river desk.\n"}
    evidence = EvidenceIndex(Corpus.build(docs), docs)
    hierarchy = SourceHierarchy(evidence, docs)
    index = PreparedEvidenceIndex(evidence, hierarchy)
    hits = index.search("Where is the blue pass issued?", 4)
    assert any(hit.chunk.id not in {c.id for c in evidence.chunks} for hit in hits)
    key = ("reader", "kb", "version", "s")
    store = ConversationStore(tmp_path / "conversations.sqlite")
    revision, _ = store.load(key, index)
    assert store.save(key, revision, (Exchange("Where?", "At the river desk.", tuple(hits)),))
    _, saved = ConversationStore(store.path).load(key, PreparedEvidenceIndex(evidence, hierarchy))
    assert [h.chunk for h in saved[0].citations] == [h.chunk for h in hits]


@pytest.mark.loopback_socketpair
def test_snapshot_http_reopens_state_and_reset_survives_restart(tmp_path, monkeypatch):
    from aegisrag import api

    model = ConversationModel()
    monkeypatch.setattr(api, "LocalChat", lambda *args: model)
    docs = {"guide.txt": "Guests sign in at the river desk."}
    corpus = Corpus.build(docs)
    snapshot = tmp_path / "index.json"
    snapshot.write_text(json.dumps({"format": "aegisrag-corpus-v1", "documents": docs,
                                  "size": 512, "overlap": 64, "snapshot": corpus.snapshot}))

    def reopen():
        return TestClient(create_app(load_service(snapshot, tmp_path, tmp_path, "fixture",
                          synthesis=True, conversation_db=tmp_path / "state.sqlite")))

    body = {"schema_version": 1, "session_id": "s", "question": "Where do guests sign in?"}
    assert reopen().post("/v1/chat/turn", json=body).json()["status"] == "answered"
    assert reopen().post("/v1/chat/turn", json={**body, "question": "Explain simply."}).json()[
        "status"] == "answered"
    assert model.plans[-1]["history"][-1]["question"] == body["question"]
    reopen().post("/v1/chat/reset", json={"schema_version": 1, "session_id": "s"})
    reopen().post("/v1/chat/turn", json=body)
    assert model.plans[-1]["history"] == []
