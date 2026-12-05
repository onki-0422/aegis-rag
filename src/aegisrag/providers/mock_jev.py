"""Scripted TypeSafe-shaped client for offline Jev adapter verification."""

from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class MockJevStep:
    probability: float | None = None
    error: Exception | None = None
    input_tokens: int | None = 100
    output_tokens: int | None = 1


class MockJevClient:
    def __init__(self, steps: list[MockJevStep]):
        self.steps = list(steps)
        self.calls: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def system_one(self, *, state, questions, model, retry, timeout):
        self.calls.append(
            {
                "state": state,
                "questions": questions,
                "model": model,
                "retry": retry,
                "timeout": timeout,
            }
        )
        if not self.steps:
            raise AssertionError("unexpected Mock Jev call")
        step = self.steps.pop(0)
        if step.error is not None:
            raise step.error
        return SimpleNamespace(
            model="mock-jev",
            nouls={
                "answerable": SimpleNamespace(noul=step.probability)
            },
            usage=SimpleNamespace(
                input_tokens=step.input_tokens,
                output_tokens=step.output_tokens,
            ),
        )
