"""Opt-in source wording is checked at startup and through the existing v1 API."""

import hashlib
import json
import subprocess

import pytest
from fastapi.testclient import TestClient

from aegisrag.api import create_app, load_service
from aegisrag.contracts import Budget
from aegisrag.retrieval.lexical import Corpus


def _files(tmp_path):
    source = "T4 rangefinder should be wiped with a soft cloth."
    documents = {"devices/guide.md": source}
    corpus = Corpus.build(documents)
    index = tmp_path / "corpus.json"
    index.write_text(json.dumps({"format": "aegisrag-corpus-v1", "snapshot": corpus.snapshot,
                                 "documents": documents, "size": 512, "overlap": 64}),
                     encoding="utf-8")
    sidecar = tmp_path / "alignment.json"
    sidecar.write_text(json.dumps({"schema_version": 1, "snapshot": corpus.snapshot,
                                  "entries": [{"document": "devices/guide.md",
                                               "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                                               "start": 0, "end": len(source),
                                               "translation": source,
                                               "aliases": [["distance meter", "rangefinder"]]}]}),
                       encoding="utf-8")
    executable = tmp_path / "llama-completion.exe"
    model_file = tmp_path / "model.gguf"
    executable.touch()
    model_file.touch()
    return index, sidecar, executable, model_file, source


def test_startup_rejects_stale_or_out_of_source_sidecar(tmp_path):
    index, sidecar, executable, model_file, _ = _files(tmp_path)
    valid = json.loads(sidecar.read_text(encoding="utf-8"))
    for broken in (dict(valid, snapshot="old"),
                   dict(valid, entries=[dict(valid["entries"][0], document="other.md")]),
                   dict(valid, entries=[dict(valid["entries"][0], end=9999)])):
        sidecar.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError):
            load_service(index, executable, model_file, "none", source_alignment=sidecar)

    sidecar.write_text(json.dumps(valid), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be combined"):
        load_service(index, executable, model_file, "none", source_alignment=sidecar,
                     verify_claims=True)


def test_source_bound_service_preserves_budget_and_caller_isolation(tmp_path, monkeypatch):
    index, sidecar, executable, model_file, source = _files(tmp_path)
    seen = []

    def completion(command, **kwargs):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, b"SUPPORTED [end of text]", b"")

    monkeypatch.setattr(subprocess, "run", completion)
    service = load_service(index, executable, model_file, "none", source_alignment=sidecar)
    first = service.turn("caller-a", "How should the T4 distance meter be wiped?")
    assert first.response.result.status == "answered"
    assert first.response.result.reason == "verified_semantic_quote"
    assert first.response.sources[0].claim == source
    assert (first.response.sources[0].start, first.response.sources[0].end) == (0, len(source))
    assert (first.response.retrieval_passes, first.response.generations) == (1, 1)
    assert len(seen) == 1 and "--grammar" in seen[0]

    isolated = service.turn("caller-b", "Can I wipe it?")
    assert (isolated.response.result.status, isolated.response.result.reason) == (
        "abstained", "missing_context")
    assert (isolated.response.retrieval_passes, isolated.response.generations) == (0, 0)

    exhausted = service.turn("caller-c", "How should the T4 distance meter be wiped?",
                             budget=Budget(1, 1, 0))
    assert (exhausted.response.result.status, exhausted.response.result.reason) == (
        "abstained", "generation_budget")
    assert exhausted.response.generations == 0 and len(seen) == 1

    unknown = service.turn("caller-d", "What is the T4 distance meter battery level?")
    assert unknown.response.result.status == "abstained"
    assert unknown.response.generations == 0 and len(seen) == 1

    followed = service.turn("caller-a", "And how should it be wiped?")
    assert followed.response.result.status == "answered"
    assert followed.response.sources[0].claim == source

    corrected = service.turn("caller-a", "Actually I meant T5. How should it be wiped?")
    assert corrected.response.result.status == "abstained"
    assert corrected.response.generations == 0


def test_source_bound_service_reports_typed_model_failures(tmp_path, monkeypatch):
    index, sidecar, executable, model_file, _ = _files(tmp_path)
    service = load_service(index, executable, model_file, "none", source_alignment=sidecar)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 120)

    monkeypatch.setattr(subprocess, "run", timeout)
    late = service.turn("caller-a", "How should the T4 distance meter be wiped?")
    assert (late.response.result.status, late.response.result.reason,
            late.response.generations) == ("error", "provider_timeout", 1)

    def failed(command, **kwargs):
        raise OSError("local process failed")

    monkeypatch.setattr(subprocess, "run", failed)
    broken = service.turn("caller-b", "How should the T4 distance meter be wiped?")
    assert (broken.response.result.status, broken.response.result.reason,
            broken.response.generations) == ("error", "local_model_failed", 1)


def test_source_bound_quote_survives_prepared_context_wrapper(tmp_path, monkeypatch):
    index, sidecar, executable, model_file, source = _files(tmp_path)

    def completion(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, b"SUPPORTED [end of text]", b"")

    monkeypatch.setattr(subprocess, "run", completion)
    service = load_service(index, executable, model_file, "none", source_alignment=sidecar,
                           source_context=True)
    turn = service.turn("caller-a", "How should the T4 distance meter be wiped?")
    assert turn.response.result.status == "answered"
    assert turn.response.sources[0].claim == source
    assert (turn.response.sources[0].start, turn.response.sources[0].end) == (0, len(source))


@pytest.mark.loopback_socketpair
def test_source_bound_v1_wire_keeps_exact_original_source(tmp_path, monkeypatch):
    index, sidecar, executable, model_file, source = _files(tmp_path)

    def completion(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, b"SUPPORTED [end of text]", b"")

    monkeypatch.setattr(subprocess, "run", completion)
    service = load_service(index, executable, model_file, "none", source_alignment=sidecar)
    client = TestClient(create_app(service, access_token="neutral-secret"))
    response = client.post("/v1/chat/turn", headers={"Authorization": "Bearer neutral-secret"},
                           json={"schema_version": 1, "session_id": "caller-a",
                                 "question": "How should the T4 distance meter be wiped?"})
    assert response.status_code == 200
    result = response.json()
    assert (result["status"], result["reason"], result["generations"]) == (
        "answered", "verified_semantic_quote", 1)
    assert result["sources"][0]["claim"] == source
    assert (result["sources"][0]["start"], result["sources"][0]["end"]) == (0, len(source))
