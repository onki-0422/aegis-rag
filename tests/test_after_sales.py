import json
import subprocess

import pytest

from aegisrag.adapters.llama_cpp import LocalChat
from aegisrag.cli import main
from aegisrag.retrieval.lexical import Corpus, Hit


@pytest.mark.parametrize(
    ("generated", "status"),
    [
        ("11 天\r\n\r\nQuestion: Why? [end of text]", "answered"),
        ("UNKNOWN [end of text]", "abstained"),
        ("a fabricated address [end of text]", "abstained"),
    ],
)
def test_import_then_query_local_generator(
    tmp_path, capsys, monkeypatch, generated, status
):
    root = tmp_path / "custom"
    root.mkdir()
    passage = "未拆封的玩具可在签收后 11 天内申请退货。"
    (root / "custom.md").write_text(passage, encoding="utf-8")
    index = str(tmp_path / "custom.json")
    main(["ingest", str(root), index])
    capsys.readouterr()
    question = "这个玩具退货有什么规定？"

    def completion(command, **kwargs):
        prompt = command[-1]
        assert passage in prompt and question in prompt
        return subprocess.CompletedProcess(command, 0, generated.encode(), b"")

    monkeypatch.setattr(subprocess, "run", completion)
    main(
        [
            "query",
            index,
            question,
            "--gguf",
            index,
            "--llama-executable",
            index,
            "--device",
            "none",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert (
        result["generations"] == 1
        and result["hits"][0]["chunk"]["document"] == "custom.md"
    )
    assert result["result"]["status"] == status
    if status == "answered":
        (source,) = result["sources"]
        assert source["document"] == "custom.md" and source["passage"] == passage
        assert result["message"] == passage[source["start"] : source["end"]] == "11 天"
    else:
        assert result["message"] == "根据现有政策无法确定。" and not result["sources"]


def test_local_generator_rejects_non_exact_quote_instead_of_truncating(tmp_path, monkeypatch):
    corpus = Corpus.build({"shipping.md": "Sketch paper ships in 2 business days of payment."})
    chunk = corpus.chunks[0]

    def completion(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 0, b"2 business days after payment. [end of text]", b""
        )

    monkeypatch.setattr(subprocess, "run", completion)
    model = tmp_path / "model.gguf"
    model.touch()
    result = LocalChat(model, model, "none").answer(
        "How long does shipping take?", [Hit(chunk, 1.0, "lexical")]
    )
    assert result.status == "abstained"
    assert result.reason == "model_output_not_in_source"
    assert result.citations == ()
