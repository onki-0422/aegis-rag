"""Ordered, credential-free provider scripts for offline tests."""

from collections import deque
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Generation:
    text: str
    usage: Usage


@dataclass(frozen=True)
class Embedding:
    vector: tuple[float, ...]
    usage: Usage


@dataclass(frozen=True)
class Step:
    operation: Literal["generate", "embed"]
    input_text: str
    # None scripts a provider timeout for exactly one matched call.
    response: Generation | Embedding | None

    def __post_init__(self) -> None:
        types = {"generate": Generation, "embed": Embedding}
        if self.operation not in types:
            raise ValueError("unknown script operation")
        if self.response is not None and not isinstance(
            self.response, types[self.operation]
        ):
            raise ValueError("response type does not match operation")


@dataclass(frozen=True)
class Script:
    version: int
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1:
            raise ValueError("unsupported script version")


class ScriptError(RuntimeError):
    """The call does not match the next scripted step."""


class MockProvider:
    def __init__(self, script: Script):
        self._pending = deque(script.steps)

    def _take(self, operation: str, text: str) -> Generation | Embedding:
        if not self._pending:
            raise ScriptError("script exhausted")
        step = self._pending[0]
        if (step.operation, step.input_text) != (operation, text):
            raise ScriptError("unexpected operation or input")
        self._pending.popleft()
        if step.response is None:
            raise TimeoutError("scripted provider timeout")
        return step.response

    def generate(self, prompt: str) -> Generation:
        response = self._take("generate", prompt)
        assert isinstance(response, Generation)
        return response

    def embed(self, text: str) -> Embedding:
        response = self._take("embed", text)
        assert isinstance(response, Embedding)
        return response
