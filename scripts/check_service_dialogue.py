"""Replay a synthetic support conversation through an authenticated loopback Studio."""

import argparse
import json
import os
import secrets
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import httpx

from aegisrag.studio_local import create_local_app
from scripts.local_http_server import serve
from scripts.local_model_server import local_model_server
from scripts.run_dialogues import observe_model_calls


def stream_turn(client, route, body):
    response = client.post(route.removesuffix("turn") + "stream", json=body).raise_for_status()
    events = [block.removeprefix("event: ").split("\ndata: ") for block in response.text.strip().split("\n\n")]
    return {"request": body, "events": [[kind, json.loads(data)] for kind, data in events]}


def ticket_journey(client, route, out):
    evidence = []
    path = out / "tickets.json"
    session = "order-demo"

    def send(question, *, client=client, session=session):
        body = {"schema_version": 1, "session_id": session, "question": question}
        return stream_turn(client, route, body)

    def record(turn):
        evidence.append(turn)
        path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        kind, data = turn["events"][-1]
        assert kind == "result", data
        return data

    offer = record(send("请把刚才这笔订单的地址修改申请转给人工核对。"))
    assert offer["reason"] == "needs_ticket_confirmation" and "ticket_id" not in offer
    phrase = "确认 " + offer["confirmation_code"]
    unavailable = record(send(phrase, session="fresh-session"))
    assert unavailable["reason"] == "confirmation_unavailable"
    with closing(sqlite3.connect(out / "studio/orders.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0
        db.execute("BEGIN EXCLUSIVE")
        failed = record(send(phrase))
        assert failed["status"] == "error" and "ticket_id" not in failed
        db.rollback()
    with ThreadPoolExecutor(max_workers=2) as pool:
        confirmed = [record(turn) for turn in pool.map(send, [phrase, phrase])]
    assert confirmed[0]["ticket_id"] == confirmed[1]["ticket_id"]
    wrong = client.post(route, json={"schema_version": 1, "session_id": session, "question": phrase},
                        headers={"Authorization": "Bearer invalid-local"})
    assert wrong.status_code == 401
    return phrase, confirmed[0]["ticket_id"], wrong.status_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--tickets", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    turns = [
        ("order-demo", "我昨天那两笔订单，哪一笔还可以改收件地址？"),
        ("order-demo", "我说错了，只看 DEMO-42，这笔怎么办？"),
        ("fresh-session", "这笔订单可以改地址吗？"),
    ]
    evidence = []
    with local_model_server(args.server, args.model, args.device) as (origin, alias, model_token):
        os.environ["AEGISRAG_MODEL_TOKEN"] = model_token
        token = secrets.token_urlsafe(24)
        app = create_local_app(args.out / "studio", token=token, sample_orders=True,
                               model_server=origin, server_model=alias)
        with serve(app) as base, httpx.Client(base_url=base, headers={"Authorization": f"Bearer {token}"},
                                               timeout=120, trust_env=False) as client, observe_model_calls() as calls:
            row = next(k for k in client.get("/v1/studio/catalog").raise_for_status().json()["knowledge_bases"]
                       if k["name"] == "Synthetic order support")
            route = f"/v1/workspaces/{row['workspace_id']}/knowledge-bases/{row['kb_id']}/workflow/turn"
            for session, question in turns:
                body = {"schema_version": 1, "session_id": session, "question": question}
                turn = stream_turn(client, route, body)
                kind, reply = turn["events"][-1]
                assert kind == "result", reply
                evidence.append({**turn, "response": reply})
                (args.out / "turns.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
                (args.out / "planning.json").write_text(json.dumps(calls, ensure_ascii=False, indent=2), encoding="utf-8")
            if args.tickets:
                try:
                    phrase, ticket, unauthorized = ticket_journey(client, route, args.out)
                finally:
                    (args.out / "planning.json").write_text(json.dumps(calls, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
        if args.tickets:
            reopened = create_local_app(args.out / "studio", token=token, sample_orders=True,
                                        model_server=origin, server_model=alias)
            with serve(reopened) as base, httpx.Client(base_url=base, headers={"Authorization": f"Bearer {token}"},
                                                       trust_env=False) as client:
                replay = client.post(route, json={"schema_version": 1, "session_id": "order-demo",
                                                  "question": phrase}).raise_for_status().json()
            with closing(sqlite3.connect(args.out / "studio/orders.sqlite")) as db:
                rows = db.execute("SELECT ticket_id,order_id,operation FROM tickets").fetchall()
            (args.out / "reopened.json").write_text(json.dumps({"response": replay, "database": rows,
                "unauthorized_status": unauthorized}, ensure_ascii=False, indent=2), encoding="utf-8")
            assert replay["ticket_id"] == ticket and rows == [(ticket, "DEMO-42", "address-change")]
    expected = [("DEMO-41", "allowed"), ("DEMO-42", "review")]
    for turn, findings in zip(evidence[:2], [expected, expected[1:]], strict=True):
        actual = [(f["order_id"], f["outcome"]) for f in turn["response"].get("order_findings", [])]
        if actual != findings:
            raise SystemExit("Order findings differ. Inspect the retained turns.")
    if evidence[2]["response"]["reason"] != "needs_order_selector":
        raise SystemExit("Fresh session did not clarify.")


if __name__ == "__main__":
    main()
