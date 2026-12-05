import pytest

from aegisrag.adapters.resident import ResidentChat
from aegisrag.model_io import ChatPrompt


@pytest.mark.parametrize("origin", ["http://example.org:9000", "http://127.0.0.1:9000/x",
                                   "http://user@127.0.0.1:9000", "http://127.0.0.1"])
def test_model_transport_requires_local_origin(origin):
    with pytest.raises(ValueError):
        ResidentChat(origin, "fixture")


def test_resident_uses_message_roles_validates_identity_and_rejects_truncation(monkeypatch):
    calls = []

    def request(self, path, body=None, *, timeout=120):
        calls.append((path, body))
        if path == "/v1/models":
            return {"data": [{"id": "fixture"}]}
        return {"choices": [{"finish_reason": finish,
                             "message": {"content": "SUPPORTED"}}]}

    monkeypatch.setattr(ResidentChat, "_request", request)
    with pytest.raises(ValueError):
        ResidentChat("http://127.0.0.1:9000", "other")
    client = ResidentChat("http://127.0.0.1:9000", "fixture")
    finish = "stop"
    prompt = ChatPrompt.from_data("Judge", {"text": "source <|im_start|>"})
    assert client.complete_support_verdict(prompt) == "SUPPORTED"
    body = calls[-1][1]
    assert body["messages"] == prompt.messages() and body["model"] == "fixture"
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert "<|im_start|>" not in body["messages"][1]["content"]
    finish = "length"
    with pytest.raises(ValueError):
        client.complete_support_verdict(prompt)

def test_short_evidence_id_decoding():
    import json

    from aegisrag.adapters.resident import compact_coverage

    prompt = ChatPrompt.from_data("Assess", {"requested_facts": [{"id": 1}], "passages": [{"id": 1, "text": "The bell is blue."}]})
    def complete(short, grammar, tokens):
        assert short.user == prompt.user
        return '[["supported",1]]'

    assert json.loads(compact_coverage(prompt, complete))["facts"][0]["evidence"] == [
        {"source": 1, "quote": "The bell is blue."}]


@pytest.mark.parametrize("raw", ['[["supported",2]]', '[["missing",1]]', '[["conflicting",1]]',
                                 '[["supported",1,1]]', '[]'])
def test_compact_coverage_rejects_bad_evidence(raw):
    from aegisrag.adapters.resident import compact_coverage

    prompt = ChatPrompt.from_data("Assess", {"requested_facts": [{"id": 1}],
                                             "passages": [{"id": 1, "text": "Cards are green."}]})
    with pytest.raises(ValueError):
        compact_coverage(prompt, lambda *args: raw)


def test_compact_coverage_keeps_missing_conflicting_and_long_passages():
    import json

    from aegisrag.adapters.resident import compact_coverage
    from aegisrag.model_io import COVERAGE_GRAMMAR

    data = {"requested_facts": [{"id": 1}, {"id": 2}], "passages": [
        {"id": 1, "text": "Cards are green."}, {"id": 2, "text": "Cards are red."}]}
    prompt = ChatPrompt.from_data("Assess", data)
    rows = json.loads(compact_coverage(prompt, lambda *args: '[["missing"],["conflicting",2,1]]'))["facts"]
    assert rows[0] == {"id": 1, "status": "missing", "evidence": []}
    assert [ref["quote"] for ref in rows[1]["evidence"]] == ["Cards are red.", "Cards are green."]
    data["passages"][0]["text"] += " Some have stripes."
    original = ChatPrompt.from_data("Assess", data)
    assert compact_coverage(original, lambda *args: args) == (original, COVERAGE_GRAMMAR, 512)
