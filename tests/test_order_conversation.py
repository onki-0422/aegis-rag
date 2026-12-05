import json

import pytest
from fastapi.testclient import TestClient

from aegisrag.knowledge import AccessScope
from aegisrag.service_orders import OrderStore, SelectionChanged
from aegisrag.studio_local import create_local_app


def test_reset_version_and_concurrent_selection_invalidate_context(tmp_path):
    store = OrderStore(tmp_path / "orders.sqlite")
    scope = AccessScope("alder", "workspace", "guide")
    store.save_selection(scope, "session", "v1", 0, ("PAR-84",), "label-copy")
    assert store.selection(scope, "session", "v1").operation == "label-copy"
    assert not store.selection(scope, "session", "v2").order_ids
    store.reset_selection(scope, "session")
    with pytest.raises(SelectionChanged):
        store.save_selection(scope, "session", "v1", 1, ("PAR-84",), "label-copy")
    assert not OrderStore(store.path).selection(scope, "session", "v1").order_ids


@pytest.mark.loopback_socketpair
def test_studio_orders_clarify_compare_correct_reset_and_stream_source(tmp_path, monkeypatch):
    class Planner:
        def __init__(self, *_):
            pass

        def complete_turn_plan(self, prompt):
            data = json.loads(prompt.user)
            action, operation, ids, day, carry = plans[data["question"]]
            return json.dumps({"action": action, "operation": operation, "ids": ids, "day": day, "carry": carry})

    plans = {
        "Can I change my delivery address?": ("check_policy", "address-change", [], "", False),
        "Orders from yesterday.": ("continue", "", [], "yesterday", False),
        "Actually just DEMO-42.": ("continue", "", ["DEMO-42"], "", False),
        "What about this one?": ("continue", "", [], "", True),
        "Check the status of DEMO-41.": ("lookup", "", ["DEMO-41"], "", False),
        "Check my order.": ("lookup", "", ["OTHER-99"], "", False),
        "Check 2026-02-31.": ("lookup", "", [], "2026-02-31", False),
        "Send it to staff.": ("handoff", "", [], "", True),
        "PAR-80 和 PAR-81 分别能办理吗？": ("check_policy", "address-change", [], "", False),
        "DEMO-41 能不能改地址？": ("check_policy", "address-change", [], "", False),
        "不要查 DEMO-41。": ("lookup", "", [], "", False),
        "请告诉我 DEMO-42 现在是什么状态。": ("lookup", "address-change", ["DEMO-42"], "", False),
    }
    monkeypatch.setattr("aegisrag.studio_local.ResidentChat", Planner)
    token = "local-synthetic-operator"
    client = TestClient(create_local_app(tmp_path, token=token, sample_orders=True, model_server="local",
                                         server_model="planner"), headers={"Authorization": f"Bearer {token}"})
    row = next(k for k in client.get("/v1/studio/catalog").json()["knowledge_bases"]
               if k["name"] == "Synthetic order support")
    root = f"/v1/workspaces/{row['workspace_id']}/knowledge-bases/{row['kb_id']}/workflow/"

    def request(question, route="turn", session="one", **fields):
        return client.post(root + route, json={"schema_version": 1, "session_id": session, "question": question, **fields})

    assert request("Can I change my delivery address?").json()["reason"] == "needs_order_selector"
    stream = request("Orders from yesterday.", "stream").text
    rows = {kind: json.loads(data) for kind, data in
            (block.removeprefix("event: ").split("\ndata: ") for block in stream.strip().split("\n\n"))}
    result = rows["result"]
    assert result["reason"] == "order_policy_checked" and "2026-03-17" in result["message"]
    assert [f["outcome"] for f in result["order_findings"]] == ["allowed", "review"]
    assert len(result["sources"]) == 2 and result["version_id"]
    assert "order_tool" in stream and "planning" in stream
    corrected = request("Actually just DEMO-42.").json()
    assert [f["order_id"] for f in corrected["order_findings"]] == ["DEMO-42"]
    offer = request("Send it to staff.").json()
    assert offer["reason"] == "needs_ticket_confirmation" and "ticket_id" not in offer
    phrase = "confirm " + offer["confirmation_code"]
    assert request(phrase, session="two").json()["reason"] == "confirmation_unavailable"
    assert request("Check the status of DEMO-41.").json()["reason"] == "order_lookup"
    assert request(phrase).json()["reason"] == "confirmation_unavailable"
    assert request("What about this one?", session="two").json()["reason"] == "needs_order_selector"
    assert client.post(root + "reset", json={"schema_version": 1, "session_id": "one"}).json()["reset"]
    assert request("What about this one?").json()["reason"] == "needs_order_selector"
    simple = request("Check the status of DEMO-41.").json()
    assert simple["reason"] == "order_lookup" and "order_findings" not in simple
    assert request("Check my order.").json()["reason"] == "unbound_order_selector"
    assert request("Check 2026-02-31.").json()["reason"] == "needs_order_date"
    assert request("PAR-80 和 PAR-81 分别能办理吗？").json()["reason"] == "order_selection_unavailable"
    assert request("DEMO-41 能不能改地址？").json()["order_findings"][0]["order_id"] == "DEMO-41"
    assert request("不要查 DEMO-41。").json()["reason"] == "needs_order_selector"
    assert request("请告诉我 DEMO-42 现在是什么状态。").json()["reason"] == "order_lookup"
    direct = request("What is my order status?", order_id="DEMO-41").json()
    assert direct["reason"] == "order_status_read"
    assert request("What about this one?").json()["order_evidence"]["orders"][0]["order_id"] == "DEMO-41"
