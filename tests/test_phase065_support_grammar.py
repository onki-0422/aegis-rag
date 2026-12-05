"""The research support verdict has a finite decoder without changing source IDs."""

import subprocess

from aegisrag.adapters.llama_cpp import LocalChat


def test_binary_support_verdict_uses_grammar_and_source_choice_does_not(tmp_path, monkeypatch):
    executable = tmp_path / "llama-completion.exe"
    model_file = tmp_path / "model.gguf"
    executable.touch()
    model_file.touch()
    seen = []

    def complete(command, **kwargs):
        seen.append(command)
        return subprocess.CompletedProcess(command, 0, b"UNSUPPORTED [end of text]", b"")

    monkeypatch.setattr(subprocess, "run", complete)
    model = LocalChat(executable, model_file, "none")
    assert model.complete_support_verdict("A neutral support prompt") == "UNSUPPORTED [end of text]"
    assert "--grammar" in seen[-1]
    assert seen[-1][seen[-1].index("--grammar") + 1] == (
        'root ::= "SUPPORTED" | "UNSUPPORTED"'
    )
    assert model.complete_source_choice("A neutral source-ID prompt") == "UNSUPPORTED [end of text]"
    assert "--grammar" not in seen[-1]
