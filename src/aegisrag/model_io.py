"""Model-neutral messages and the constrained local generation contracts."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

_DEADLINE: ContextVar[float | None] = ContextVar("completion_deadline", default=None)


@contextmanager
def turn_deadline(seconds: float):
    proposed = perf_counter() + seconds
    parent = _DEADLINE.get()
    token = _DEADLINE.set(min(parent, proposed) if parent is not None else proposed)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def completion_timeout(limit: float = 120) -> float:
    deadline = _DEADLINE.get()
    if deadline is None:
        return limit
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise TimeoutError("conversation deadline elapsed")
    return min(limit, remaining)


def clean_completion(output: str) -> str:
    return output.strip().removesuffix("[end of text]").strip()

REPLY_GRAMMAR = r'''root ::= "{" ws "\"answer\"" ws ":" ws string ws "," ws "\"sources\"" ws ":" ws "[" ws ids? ws "]" ws "}"
string ::= "\"" ([^"\\\x00-\x1f] | "\\" ["\\/bfnrt])* "\""
ids ::= [1-4] (ws "," ws [1-4])*
ws ::= [ \t\n\r]*'''

_PLAN_RULES = r'''fields ::= "\"action\"" ws ":" ws action ws "," ws "\"queries\"" ws ":" ws "[" ws (string (ws "," ws string)?)? ws "]" ws "," ws "\"clarification\"" ws ":" ws string
action ::= "\"" ("answer" | "compare" | "steps" | "explain" | "clarify") "\""
string ::= "\"" ([^"\\\x00-\x1f] | "\\" ["\\/bfnrt])* "\""
ws ::= [ \t\n\r]?'''

PLAN_GRAMMAR = r'''root ::= "{" ws fields ws "," ws "\"parts\"" ws ":" ws "[" ws part (ws "," ws part)* ws "]" ws "}"
part ::= "{" ws "\"quote\"" ws ":" ws string ws "," ws "\"lookup\"" ws ":" ws string ws "}"
''' + _PLAN_RULES


def grouped_plan_grammar(count: int) -> str:
    if not 2 <= count <= 4:
        raise ValueError("two to four request fragments expected")
    slots = ' ws "," ws '.join(["slot"] * count)
    return (r'root ::= "{" ws "\"requested_values\"" ws ":" ws "[" ws ' + slots
            + r' ws "]" ws "," ws fields ws "}"' + '\nslot ::= "null" | string\n' + _PLAN_RULES)


STATE_GRAMMAR = r'''root ::= "{" ws "\"topic\"" ws ":" ws topic ws "," ws "\"goal\"" ws ":" ws string ws "," ws "\"objects\"" ws ":" ws selection ws "," ws "\"constraints\"" ws ":" ws "[" ws (constraint (ws "," ws constraint)*)? ws "]" ws "}"
topic ::= "\"" ("continue" | "new") "\""
selection ::= "null" | "{" ws "\"quote\"" ws ":" ws string ws "," ws "\"names\"" ws ":" ws "[" ws (string (ws "," ws string)*)? ws "]" ws "}"
constraint ::= "{" ws "\"name\"" ws ":" ws string ws "," ws "\"value\"" ws ":" ws string ws "," ws "\"quote\"" ws ":" ws string ws "}"
string ::= "\"" ([^"\\\x00-\x1f] | "\\" ["\\/bfnrt])* "\""
ws ::= [ \t\n\r]*'''

COVERAGE_GRAMMAR = r'''root ::= "{" ws "\"facts\"" ws ":" ws "[" ws fact (ws "," ws fact)* ws "]" ws "}"
fact ::= "{" ws "\"id\"" ws ":" ws [1-4] ws "," ws "\"evidence\"" ws ":" ws "[" ws (absent | found) ws "}"
absent ::= "]" ws "," ws "\"status\"" ws ":" ws "\"missing\""
found ::= excerpt (ws "," ws excerpt)* ws "]" ws "," ws "\"status\"" ws ":" ws "\"" ("supported" | "conflicting") "\""
excerpt ::= "{" ws "\"source\"" ws ":" ws [1-8] ws "," ws "\"quote\"" ws ":" ws string ws "}"
string ::= "\"" ([^"\\\x00-\x1f] | "\\" ["\\/bfnrt])+ "\""
ws ::= [ \t\n\r]*'''

SUPPORT_GRAMMAR = 'root ::= "SUPPORTED" | "UNSUPPORTED"'


@dataclass(frozen=True)
class ChatPrompt:
    system: str
    user: str
    grammar: str | None = None

    @classmethod
    def from_data(cls, instruction: str, data: dict, *, grammar: str | None = None):
        return cls(instruction, json.dumps(data, ensure_ascii=False).replace("<|", "<｜"), grammar)

    def messages(self):
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]

    def chatml(self) -> str:
        return (f"<|im_start|>system\n{self.system}<|im_end|>\n"
                f"<|im_start|>user\n{self.user}<|im_end|>\n<|im_start|>assistant\n")
