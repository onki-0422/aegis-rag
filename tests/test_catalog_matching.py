import json

import pytest
from fastapi.testclient import TestClient

from aegisrag.catalog_conversation import ATTRIBUTE_DOCUMENT
from aegisrag.catalog_matching import CatalogTable, Requirements
from aegisrag.catalog_requirements import extract_requirements
from aegisrag.knowledge import AccessScope, KnowledgeCatalog
from aegisrag.studio_local import create_local_app


def test_catalog_compares_complete_configurations_and_preserves_exact_source_ranges():
    source = (
        "display\tBase\tports\t1\n"
        "display\tBase\tcapacity\t12\n"
        "display\tPlus\tports\t2\n"
        "display\tPlus\tcapacity\t8\n"
        "display\tPlus\tconnector\t1\n"
        "display\tUnknown\tports\t2\n"
    )
    table = CatalogTable.parse("options.tsv", source)
    assert not table.match(Requirements({"ports": 2, "capacity": 12}))
    options = table.match(Requirements({"ports": 2, "capacity": 8}, {"connector": 1}))
    assert [(option.configuration, option.preference_count) for option in options] == [("Plus", 1)]
    for cell in options[0].cells.values():
        quote = cell.source
        assert source[quote.start:quote.end] == quote.claim
    no_connector = table.match(Requirements({"ports": 2}))
    assert [option.configuration for option in no_connector] == ["Plus", "Unknown"]
    assert "connector" not in no_connector[1].cells


def test_extraction_preserves_units_counts_and_preferences():
    assert extract_requirements("需要预装 24 GB 内存，接两台 HDMI 的显示器，最好有 2 TB SSD。") == Requirements(
        {"memory_gb": 24, "hdmi": 2}, {"storage_gb": 2000}
    )
    assert extract_requirements("最多 8 GB 内存") is None


@pytest.mark.loopback_socketpair
def test_studio_catalog_matches_followup_and_reset_without_using_model_for_specs(tmp_path, monkeypatch):
    class Planner:
        def __init__(self, *_):
            pass

        def complete_turn_plan(self, prompt):
            context = json.loads(prompt.user)
            assert "Willow" not in prompt.user and "Driftwood" not in prompt.user
            if context["question"] == "Which is suitable for keeping a local archive?":
                return json.dumps({"action": "recommend",
                                   "axes": [{"field": "storage_gb", "minimum": 1000}],
                                   "followup": "workload"})
            assert context["question"] == "It will store my recordings."
            assert "Which is suitable for keeping a local archive?" in context["earlier_questions"]
            return json.dumps({"action": "refine",
                               "axes": [{"field": "storage_gb", "minimum": 2000}], "followup": "none"})

    monkeypatch.setattr("aegisrag.studio_local.ResidentChat", Planner)
    token = "local-neutral-catalog"
    client = TestClient(create_local_app(tmp_path, token=token, model_server="local", server_model="unused"),
                        headers={"Authorization": f"Bearer {token}"})
    row = client.get("/v1/studio/catalog").json()["knowledge_bases"][0]
    root = f"/v1/workspaces/{row['workspace_id']}/knowledge-bases/{row['kb_id']}/workflow/"
    source = (
        "Driftwood\tLow\tmemory_gb\t8\n"
        "Driftwood\tLow\tusb4\t1\n"
        "Driftwood\tLow\tstorage_gb\t512\n"
        "Stone\tBase\tmemory_gb\t16\n"
        "Willow\tMax\tmemory_gb\t16\n"
        "Willow\tMax\tusb4\t1\n"
        "Willow\tMax\tstorage_gb\t1000\n"
    )
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    catalog.publish(AccessScope("local-reader", row["workspace_id"], row["kb_id"]), {ATTRIBUTE_DOCUMENT: source})

    def ask(question):
        return client.post(root+"turn", json={"schema_version": 1, "session_id": "one",
                                             "question": question}).json()

    first = ask("请推荐预装 16 GB 内存的配置。")
    assert first["reason"] == "catalog_options" and "Stone" in first["message"] and "Driftwood" not in first["message"]
    fact = ask("Willow 的 SSD 容量是多少？")
    assert fact["reason"] == "catalog_specification" and "1000 GB" in fact["message"]
    assert len(fact["sources"]) == 1
    quote = fact["sources"][0]
    assert source[quote["start"]:quote["end"]] == "Willow\tMax\tstorage_gb\t1000"
    followup = ask("还必须有 USB4，哪款合适？")
    assert "Willow" in followup["message"] and "Stone" not in followup["message"] and "Driftwood" not in followup["message"]
    assert all(source[s["start"]:s["end"]] == s["claim"] for s in followup["sources"])
    assert client.post(root+"reset", json={"schema_version": 1, "session_id": "one"}).json()["reset"]
    assert "Driftwood" in ask("还必须有 USB4，哪款合适？")["message"]
    recommendation = ask("Which is suitable for keeping a local archive?")
    assert recommendation["reason"] == "catalog_use_case"
    assert "Willow" in recommendation["message"] and "keeping a local archive" in recommendation["message"]
    assert all(source[s["start"]:s["end"]] == s["claim"] for s in recommendation["sources"])
    refined = ask("It will store my recordings.")
    assert refined["reason"] == "catalog_use_case" and "Willow" in refined["message"]
    assert "参考 2000 GB" in refined["message"] and "SSD 1000 GB" in refined["message"]


@pytest.mark.loopback_socketpair
def test_catalog_specification_stream_clarifies_versions_and_preserves_fallback(tmp_path, monkeypatch):
    attempts = []

    class Planner:
        def __init__(self, *_):
            pass

        def complete_turn_plan(self, prompt):
            if prompt.grammar:
                attempts.append(json.loads(prompt.user)["question"])
            raise TimeoutError

    monkeypatch.setattr("aegisrag.studio_local.ResidentChat", Planner)
    token = "fixture-specifications"
    client = TestClient(create_local_app(tmp_path, token=token, model_server="local", server_model="unused"),
                        headers={"Authorization": f"Bearer {token}"})
    row, *other = client.get("/v1/studio/catalog").json()["knowledge_bases"]
    scope = AccessScope("local-reader", row["workspace_id"], row["kb_id"])
    route = f"/v1/workspaces/{scope.workspace_id}/knowledge-bases/{scope.kb_id}/workflow/turn"
    catalog = KnowledgeCatalog(tmp_path / "catalog.sqlite")
    source = "Birch\tBase\tmemory_gb\t8\nBirch\tPlus\tmemory_gb\t16\n"
    version = catalog.publish(scope, {ATTRIBUTE_DOCUMENT: source}).version

    def ask(question, path=route):
        body = {"schema_version": 1, "session_id": "same-session", "question": question}
        response = client.post(path.removesuffix("turn") + "stream", json=body)
        assert response.status_code == 200
        events = [(kind.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
                  for kind, data in (block.split("\n", 1) for block in response.text.strip().split("\n\n"))]
        assert events[-1][0] == "result"
        spans = [event for kind, event in events if kind == "span"]
        assert {e["span_id"] for e in spans if e["status"] == "started"} == {
            e["span_id"] for e in spans if e["status"] in {"finished", "failed"}}
        return events[-1][1]

    ambiguous = ask("What is the RAM of Birch?")
    assert ambiguous["reason"] == "catalog_specification_needs_configuration"
    assert ambiguous["status"] == "abstained" and not ambiguous["sources"]
    assert "Birch (Base)" in ambiguous["message"] and "Birch (Plus)" in ambiguous["message"]
    selected = "What is the RAM of Birch (Plus)?"
    answer = ask(selected)
    assert answer["status"] == "answered" and "16 GB" in answer["message"]
    assert answer["version_id"] == version.id
    updated = catalog.publish(scope, {ATTRIBUTE_DOCUMENT: source.replace("\t16\n", "\t24\n")}).version
    answer = ask(selected)
    assert "24 GB" in answer["message"] and answer["version_id"] == updated.id
    denied = client.post(route, json={"schema_version": 1, "session_id": "same-session", "question": selected},
                         headers={"Authorization": "Bearer invalid"})
    assert denied.status_code == 401
    other_route = route.replace(scope.kb_id, other[0]["kb_id"])
    assert not ask(selected, other_route)["sources"]
    assert ask("Birch 现在多少钱？")["reason"] == "catalog_live_data_missing"
    assert not attempts

    misses = ["What is the GPU of Birch?", "What is the RAM of Birch, and can it run my software?"]
    for question in misses:
        assert ask(question)["reason"] == "catalog_unavailable"
    assert attempts == misses
