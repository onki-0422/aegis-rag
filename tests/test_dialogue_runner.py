import json
from pathlib import Path

import httpx
import pytest

from aegisrag.dialogue_contract import load_dialogue_inputs
from aegisrag.dialogue_runner import run_dialogues

FIXTURE = Path(__file__).parent / "fixtures/phase14/dialogues_v1"


def test_interrupted_dialogue_retains_setup_and_failed_scored_request(tmp_path):
    inputs = load_dialogue_inputs(FIXTURE, "development")
    dialogue = inputs.dialogues["listening-desk"]

    def handle(request):
        body = json.loads(request.content)
        if body["question"] == dialogue.setup_turns[0]:
            return httpx.Response(200, json={"response": {"snapshot": inputs.snapshot},
                                             "events": [], "trace_id": "setup"})
        return httpx.Response(503)

    report = tmp_path / "turns.jsonl"
    with (httpx.Client(base_url="http://fixture", transport=httpx.MockTransport(handle)) as client,
          pytest.raises(httpx.HTTPStatusError)):
        run_dialogues(inputs, ["listening-desk"], "snapshot", client, "/debug/turn", inputs.snapshot, report)
    setup, failed = (json.loads(line) for line in report.read_text(encoding="utf-8").splitlines())
    assert (setup["phase"], setup["turn"], setup["trace_id"]) == ("setup", 1, "setup")
    assert (failed["phase"], failed["turn"], failed["http_status"]) == ("scored", 1, 503)
    assert setup["request"]["session_id"] == failed["request"]["session_id"]
    assert "response" not in failed and failed["request"]["question"] == dialogue.turns[0]


def test_studio_terminal_error_preserves_prior_tool_events(tmp_path):
    inputs = load_dialogue_inputs(FIXTURE, "development")
    stream = ('event: trace\ndata: {"trace_id":"abc"}\n\n'
              'event: span\ndata: {"trace_id":"abc","stage":"retrieval"}\n\n'
              'event: error\ndata: {"code":"workflow_failed"}\n\n')
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=stream))
    report = tmp_path / "turns.jsonl"
    with (httpx.Client(base_url="http://fixture", transport=transport) as client,
          pytest.raises(ValueError, match="Studio stream failed")):
        run_dialogues(inputs, ["compare-seats"], "studio", client, "/stream", "v1", report)
    row = json.loads(report.read_text(encoding="utf-8"))
    assert row["events"][0]["stage"] == "retrieval" and row["trace_id"] == "abc"
    assert row["stream_error"]["code"] == "workflow_failed" and "response" not in row
