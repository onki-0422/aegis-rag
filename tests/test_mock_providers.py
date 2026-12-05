import socket

import pytest

from aegisrag.providers.mock import (
    Embedding,
    Generation,
    MockProvider,
    Script,
    ScriptError,
    Step,
    Usage,
)


def test_replay_including_usage():
    generation = Generation("local answer", Usage(4, 2))
    embedding = Embedding((0.5, 0.25), Usage(2, 0))
    script = Script(
        1, (Step("generate", "query", generation), Step("embed", "doc", embedding))
    )
    for _ in range(2):
        provider = MockProvider(script)
        assert provider.generate("query") == generation
        assert provider.embed("doc") == embedding
        with pytest.raises(ScriptError, match="exhausted"):
            provider.embed("doc")


def test_unexpected_calls_preserve_step_and_timeout_consumes_it():
    provider = MockProvider(Script(1, (Step("generate", "query", None),)))
    with pytest.raises(ScriptError, match="unexpected"):
        provider.generate("other")
    with pytest.raises(ScriptError, match="unexpected"):
        provider.embed("query")
    with pytest.raises(TimeoutError, match="scripted"):
        provider.generate("query")
    with pytest.raises(ScriptError, match="exhausted"):
        provider.generate("query")


def test_invalid_script():
    with pytest.raises(ValueError, match="version"):
        Script(2, ())
    with pytest.raises(ValueError, match="response type"):
        Step("embed", "doc", Generation("wrong", Usage(1, 1)))


@pytest.mark.parametrize("family", [socket.AF_INET, socket.AF_INET6])
def test_offline_fixture_denies_sockets(family):
    with pytest.raises(AssertionError, match="network disabled"):
        socket.socket(family)


def test_offline_fixture_denies_lookup():
    with pytest.raises(AssertionError, match="network disabled"):
        socket.getaddrinfo("example.invalid", 443)
