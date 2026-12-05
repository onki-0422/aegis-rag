import json
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from aegisrag.retrieval.lexical import Corpus, read_documents

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ROOT / "examples/synthetic-shop/policies"
ALTERNATE = ROOT / "examples/synthetic-shop/alternate"
CLIENT_FILE = ROOT / "examples/synthetic-shop/platform_client.py"
SERVER_FILE = ROOT / "tests/fixtures/phase4/mock_server.py"

pytestmark = pytest.mark.loopback_socketpair


def unused_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def server(root, tmp_path):
    docs = read_documents(root)
    corpus = Corpus.build(docs)
    index = tmp_path / f"{root.name}-{corpus.snapshot[:8]}.json"
    index.write_text(
        json.dumps(
            {
                "format": "aegisrag-corpus-v1",
                "snapshot": corpus.snapshot,
                "documents": docs,
                "size": 512,
                "overlap": 64,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    port = unused_port()
    process = subprocess.Popen(
        [sys.executable, str(SERVER_FILE), str(index), "--port", str(port)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise AssertionError(f"mock server exited: {process.stderr.read()}")
            try:
                with urlopen(base + "/openapi.json", timeout=0.2) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                time.sleep(0.05)
        else:
            raise AssertionError("mock server did not start")
        yield base, corpus
    finally:
        process.terminate()
        process.wait(timeout=5)
        process.stderr.close()


def run_client(base, session, question=None, *, reset=False):
    command = [
        sys.executable,
        str(CLIENT_FILE),
        "--base-url",
        base,
        "--session",
        session,
        "--json",
    ]
    command += ["--reset"] if reset else [question]
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=True, timeout=10
    )
    return json.loads(completed.stdout)


def test_independent_http_client_conversation_and_corpus_switch(tmp_path):
    assert "aegisrag" not in CLIENT_FILE.read_text(encoding="utf-8")
    question = "云绘画笔 P8 未拆封退货期限？"
    with server(POLICIES, tmp_path) as (base, corpus):
        first = run_client(base, "a", question)
        lamp = run_client(base, "b", "阅读灯 L2 保修多久？")
        followup = run_client(base, "a", "那它的退货期限呢？")
        missing = run_client(base, "a", "它的退货仓库街道地址？")
        clarify = run_client(base, "fresh", "它的退货期呢？")
        reset = run_client(base, "a", reset=True)
        after_reset = run_client(base, "a", "它的退货期呢？")
        assert (first["status"], first["message"], first["snapshot"]) == (
            "answered",
            "14 个自然日",
            corpus.snapshot,
        )
        assert (lamp["message"], lamp["sources"][0]["document"]) == (
            "12 个月",
            "warranty.md",
        )
        assert followup["message"] == "14 个自然日"
        assert "画笔" in followup["resolved_query"]
        assert "阅读灯" not in followup["resolved_query"]
        assert missing["status"] == "abstained" and missing["sources"] == []
        assert clarify["reason"] == after_reset["reason"] == "missing_context"
        assert reset["reset"] is True
        source = first["sources"][0]
        assert source["document"] == "returns.md"
        assert read_documents(POLICIES)["returns.md"][source["start"] : source["end"]] == first["message"]

    with server(ALTERNATE, tmp_path) as (base, alternate):
        switched = run_client(base, "a", question)
        assert switched["status"] == "answered"
        assert switched["message"] == "21 个自然日"
        assert switched["snapshot"] == alternate.snapshot != corpus.snapshot
        source = switched["sources"][0]
        assert read_documents(ALTERNATE)["returns.md"][source["start"] : source["end"]] == switched["message"]
    print(
        json.dumps(
            {
                "main": {
                    "snapshot": first["snapshot"],
                    "answer": first["message"],
                    "source": first["sources"][0],
                    "followup": followup["message"],
                    "other_session": lamp["message"],
                    "insufficient": missing["message"],
                    "clarification": clarify["message"],
                    "after_reset": after_reset["reason"],
                },
                "alternate": {
                    "snapshot": switched["snapshot"],
                    "answer": switched["message"],
                    "source": switched["sources"][0],
                },
            },
            ensure_ascii=False,
        )
    )
