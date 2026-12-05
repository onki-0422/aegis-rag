import json

import pytest
from fastapi.testclient import TestClient

from aegisrag.contracts import AnswerResult
from aegisrag.grounded import GroundedGenerator
from aegisrag.intent import DecisionEngine, IntentDecision
from aegisrag.knowledge import KnowledgeCatalog
from aegisrag.studio_api import create_catalog_app
from aegisrag.trace_store import TraceStore
from aegisrag.workflow import MockOrderStore, SupportWorkflow


class MissingModel:
    def answer(self, query, hits):
        return AnswerResult(1, "abstained", None, (), "model_output_not_in_source")


class SmallTalkProvider:
    provider_id = "local-fixture-v1"

    def classify(self, request, *, deadline):
        return IntentDecision(1, "small_talk")


@pytest.mark.loopback_socketpair
def test_studio_catalog_provider_choice_upload_and_replay(tmp_path):
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    own_workspace = catalog.create_workspace("reader")
    own_kb = catalog.create_knowledge_base("reader", own_workspace, "Guide")
    foreign_workspace = catalog.create_workspace("foreign")
    catalog.create_knowledge_base("foreign", foreign_workspace, "Other")
    workflow = SupportWorkflow(catalog, DecisionEngine(primary=SmallTalkProvider()),
                               GroundedGenerator(MissingModel()), MockOrderStore([]))
    trace_path = tmp_path / "traces.sqlite"
    app = create_catalog_app(catalog, {"own-token": "reader", "other-token": "foreign"},
                             workflow=workflow, trace_store=TraceStore(trace_path))
    client = TestClient(app)
    shell = client.get("/studio")
    assert shell.status_code == 200 and "Knowledge Studio" in shell.text
    assert client.get("/studio/assets/app.js").status_code == 200
    assert client.get("/studio/assets/style.css").status_code == 200
    own = {"Authorization": "Bearer own-token"}
    manifest = client.get("/v1/studio/catalog", headers=own)
    assert manifest.status_code == 200
    assert manifest.json()["knowledge_bases"] == [
        {"workspace_id": own_workspace, "kb_id": own_kb, "name": "Guide",
         "version_id": None, "documents": []}]
    assert manifest.json()["providers"] == ["rules-v1", "local-fixture-v1"]
    assert client.get("/v1/studio/catalog").status_code == 401
    assert foreign_workspace not in json.dumps(manifest.json())
    assert client.get("/v1/studio/catalog", headers={"Authorization": "Bearer other-token"}
                      ).json()["knowledge_bases"][0]["name"] == "Other"

    root = f"/v1/workspaces/{own_workspace}/knowledge-bases/{own_kb}"
    upload = client.post(f"{root}/documents?name=guide.md&request_id=upload-1",
                         headers=own, content=b"Lantern uses a blue cable.\n")
    assert upload.status_code == 200 and upload.json()["status"] == "ready"
    job = client.get(f"{root}/jobs/{upload.json()['id']}", headers=own)
    assert job.json()["status"] == "ready"
    updated = client.get("/v1/studio/catalog", headers=own).json()
    assert updated["knowledge_bases"][0]["documents"] == [
        {"name": "guide.md", "document_id": upload.json()["document_id"]}]
    document = client.get(f"{root}/documents/{upload.json()['document_id']}", headers=own)
    assert document.json()["source"] == "Lantern uses a blue cable.\n"
    assert document.json()["chunks"][0]["text"] == "Lantern uses a blue cable."
    assert document.json()["chunks"][0]["start"] == 0

    request = {"schema_version": 1, "session_id": "studio-session",
               "question": "What cable does the lantern use?"}
    invalid = client.post(f"{root}/workflow/turn", headers=own,
                          json={**request, "provider_id": "unconfigured"})
    assert invalid.status_code == 400
    local = client.post(f"{root}/workflow/turn", headers=own,
                        json={**request, "provider_id": "local-fixture-v1"})
    assert local.json()["decision"]["intent"] == "small_talk"
    rules = client.post(f"{root}/workflow/turn", headers=own,
                        json={**request, "provider_id": "rules-v1"})
    assert rules.json()["status"] == "answered" and rules.json()["sources"]
    stream = client.post(f"{root}/workflow/stream", headers=own,
                         json={**request, "provider_id": "rules-v1"})
    assert stream.status_code == 200 and "event: span" in stream.text
    trace_id = json.loads(stream.text.split("data: ", 1)[1].split("\n", 1)[0])["trace_id"]
    reloaded = TestClient(create_catalog_app(KnowledgeCatalog(catalog.path),
                                             {"own-token": "reader"},
                                             trace_store=TraceStore(trace_path)))
    saved = reloaded.get(f"{root}/traces/{trace_id}", headers=own)
    assert saved.status_code == 200 and saved.json()["status"] == "finished"
    assert any(event["metadata"].get("cited_chunk_ids") for event in saved.json()["events"])
