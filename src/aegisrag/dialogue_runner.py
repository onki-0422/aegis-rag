"""Execute and record one split of user turns over the local product HTTP APIs."""

import json
from time import perf_counter
from uuid import uuid4

from aegisrag.dialogue_contract import DialogueInputs


def _read_studio_result(response, row):
    row["events"] = []
    for frame in response.text.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
        kind, data = frame.split("\n", 1)
        payload = json.loads(data.removeprefix("data: "))
        if kind == "event: trace" and "trace_id" not in row:
            row["trace_id"] = payload["trace_id"]
        elif kind == "event: span":
            row["events"].append(payload)
        elif kind == "event: result" and "response" not in row:
            row["response"] = payload
        elif kind == "event: error":
            row["stream_error"] = payload
            raise ValueError("Studio stream failed")
        else:
            raise ValueError(f"unexpected Studio stream event: {kind}")
    if ("response" not in row or not row.get("trace_id")
            or any(e["trace_id"] != row["trace_id"] for e in row["events"])):
        raise ValueError("incomplete Studio trace or terminal result")


def run_dialogues(inputs: DialogueInputs, case_ids, interface, client, route, version, output, model_calls=None):
    with output.open("x", encoding="utf-8") as file:
        for case_id in case_ids:
            dialogue = inputs.dialogues[case_id]
            session = uuid4().hex
            for phase, turns in (("setup", dialogue.setup_turns), ("scored", dialogue.turns)):
                for number, question in enumerate(turns, 1):
                    body = {"schema_version": 1, "session_id": session, "question": question}
                    if interface == "studio":
                        body["provider_id"] = "knowledge-first-v1"
                    if model_calls is not None:
                        model_calls.clear()
                    row = {"case_id": case_id, "phase": phase, "turn": number, "interface": interface,
                           "route": route, "source_version": version, "request": body}
                    started = perf_counter()
                    try:
                        response = client.post(route, json=body)
                        row["http_status"] = response.status_code
                        response.raise_for_status()
                        if interface == "snapshot":
                            wire = response.json()
                            row.update(response=wire["response"], events=wire["events"], trace_id=wire["trace_id"])
                        else:
                            _read_studio_result(response, row)
                        reply = row["response"]
                        actual_version = reply["snapshot"] if interface == "snapshot" else reply["version_id"]
                        if actual_version is not None and actual_version != version:
                            raise ValueError("response source version changed")
                    except Exception as exc:
                        row["capture_error"] = type(exc).__name__
                        raise
                    finally:
                        row["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
                        if model_calls is not None:
                            row["model_calls"] = model_calls
                        file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        file.flush()
