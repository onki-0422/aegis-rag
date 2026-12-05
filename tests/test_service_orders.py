import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime

import pytest
from fastapi.testclient import TestClient

from aegisrag.knowledge import AccessScope
from aegisrag.service_orders import Order, OrderStore
from aegisrag.studio_local import create_local_app


def test_scope_and_calendar_day_are_applied_before_returning_order_fields(tmp_path):
    day = date(2026, 3, 17)
    store = OrderStore(tmp_path / "orders.sqlite")
    owner = AccessScope("alder", "east", "help")
    other = AccessScope("birch", "east", "help")
    store.seed(owner, [Order("AB-12", "pending", day), Order("AB-13", "delivered", date(2026, 3, 16))])
    store.seed(other, [Order("AB-12", "in_transit", day)])
    reopened = OrderStore(store.path)
    observed = reopened.on_day(owner, day)
    assert observed.orders == (Order("AB-12", "pending", day),)
    assert observed.read_at.utcoffset() == datetime.now(UTC).utcoffset()
    assert reopened.by_id(other, "AB-12").orders[0].status == "in_transit"
    for outside in (AccessScope("alder", "west", "help"), AccessScope("alder", "east", "other")):
        assert not reopened.by_id(outside, "AB-12").orders
        assert not reopened.on_day(outside, day).orders


@pytest.mark.loopback_socketpair
def test_sample_order_returns_typed_evidence_and_recovers_after_restart(tmp_path):
    token = "local-synthetic-operator"
    for _ in range(2):
        client = TestClient(create_local_app(tmp_path, token=token, sample_orders=True),
                            headers={"Authorization": f"Bearer {token}"})
        catalog = client.get("/v1/studio/catalog").json()["knowledge_bases"]
        kb = next(row for row in catalog if row["name"] == "Synthetic order support")
        route = f"/v1/workspaces/{kb['workspace_id']}/knowledge-bases/{kb['kb_id']}/workflow/turn"
        request = {"schema_version": 1, "session_id": "neutral-session", "question": "Where is my order?",
                   "order_id": "DEMO-41"}
        wire = client.post(route, json=request).json()
        assert wire["reason"] == "order_status_read"
        read = wire["order_evidence"]
        assert read["orders"] == [{"order_id": "DEMO-41", "status": "pending", "placed_on": "2026-03-17"}]
        assert datetime.fromisoformat(read["read_at"]).tzinfo
        assert client.post(route, json=request, headers={"Authorization":"Bearer wrong"}).status_code == 401
        day_request = {k: v for k, v in request.items() if k != "order_id"}
        day_request["question"] = "What is the status of my orders from 2026-03-17?"
        day_read = client.post(route, json=day_request).json()
        assert day_read["reason"] == "orders_by_day"
        assert [o["order_id"] for o in day_read["order_evidence"]["orders"]] == ["DEMO-41", "DEMO-42"]
    with closing(sqlite3.connect(tmp_path / "orders.sqlite")) as db:
        db.execute("BEGIN EXCLUSIVE")
        failed = client.post(route, json=request).json()
        assert failed["status"] == "error" and failed["reason"] == "order_tool_failed"
        assert "order_evidence" not in failed and "sqlite" not in failed["message"].lower()
        db.rollback()
    assert client.post(route, json=request).json()["order_status"] == "pending"
