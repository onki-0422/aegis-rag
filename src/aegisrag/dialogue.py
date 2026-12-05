"""Domain-neutral active-issue state and bounded source-backed clarification profiles."""

import re
import secrets
import unicodedata
from dataclasses import dataclass, field


def _keys(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) or set(value) - set(required) - set(optional):
        raise ValueError(f"expected fields: {required}")


def _text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 4000:
        raise ValueError("expected nonempty bounded text")
    return value.strip()


@dataclass(frozen=True)
class ClarificationField:
    id: str
    label: str
    question: str
    values: dict[str, tuple[str, ...]]
    evidence: dict

    def extract(self, message):
        found = {}
        for key, aliases in self.values.items():
            for alias in aliases:
                pattern = re.escape(alias)
                if alias.isascii():
                    pattern = r"(?<![A-Za-z0-9_])" + pattern + r"(?![A-Za-z0-9_])"
                for match in re.finditer(pattern, message, re.IGNORECASE):
                    if re.search(r"(?:不是|并非|不选|不要|非)\s*$", message[:match.start()]):
                        continue
                    found[key] = aliases[0]
        return next(iter(found.values())) if len(found) == 1 else None


@dataclass(frozen=True)
class Topic:
    id: str
    triggers: tuple[str, ...]
    needs: tuple[str, ...]
    conclusion: dict | None = None
    conclusions: tuple[dict, ...] = ()


@dataclass(frozen=True)
class DialogueProfile:
    fields: dict[str, ClarificationField]
    topics: tuple[Topic, ...]

    @classmethod
    def from_dict(cls, data, documents):
        _keys(data, ("schema_version", "fields", "topics"))
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("unknown dialogue profile version")
        if not isinstance(data["fields"], list) or not isinstance(data["topics"], list):
            raise TypeError("expected profile lists")
        if len(data["fields"]) > 32 or len(data["topics"]) > 32:
            raise ValueError("profile too large")
        docs = {name: unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
                for name, text in documents.items()}
        fields = {}
        for row in data["fields"]:
            _keys(row, ("id", "label", "question", "values", "evidence"))
            identifier, label, question = (_text(row[k]) for k in ("id", "label", "question"))
            if identifier in fields:
                raise ValueError("duplicate clarification field")
            _keys(row["evidence"], ("document", "quote"))
            document = _text(row["evidence"]["document"])
            quote = _text(row["evidence"]["quote"])
            if document not in docs or quote not in docs[document]:
                raise ValueError("clarification requirement must cite the loaded source")
            start = docs[document].index(quote)
            values = row["values"]
            if not isinstance(values, dict) or not values or len(values) > 64:
                raise ValueError("expected bounded finite choices")
            parsed, seen = {}, set()
            for key, aliases in values.items():
                _text(key)
                if not isinstance(aliases, list) or not aliases or len(aliases) > 32:
                    raise ValueError("expected nonempty aliases")
                aliases = tuple(_text(a) for a in aliases)
                if any(a.casefold() in seen for a in aliases):
                    raise ValueError("ambiguous duplicate field alias")
                seen.update(a.casefold() for a in aliases)
                parsed[key] = aliases
            fields[identifier] = ClarificationField(identifier, label, question, parsed, {
                "document": document, "quote": quote, "start": start, "end": start + len(quote),
            })
        topics, identifiers = [], set()
        for row in data["topics"]:
            _keys(row, ("id", "triggers", "needs"), ("conclusion", "conclusions"))
            identifier = _text(row["id"])
            if identifier in identifiers:
                raise ValueError("duplicate topic")
            identifiers.add(identifier)
            if not isinstance(row["triggers"], list) or not row["triggers"]:
                raise ValueError("expected topic triggers")
            triggers = tuple(_text(t) for t in row["triggers"])
            if not isinstance(row["needs"], list) or any(k not in fields for k in row["needs"]):
                raise ValueError("unknown required field")
            conclusion = row.get("conclusion")
            if conclusion is not None:
                _keys(conclusion, ("document", "quote"))
                document, quote = (_text(conclusion[k]) for k in ("document", "quote"))
                if document not in docs or quote not in docs[document]:
                    raise ValueError("topic conclusion must be exact loaded source text")
                start = docs[document].index(quote)
                conclusion = {"document": document, "quote": quote,
                              "start": start, "end": start + len(quote)}
            routes = row.get("conclusions", [])
            if not isinstance(routes, list) or len(routes) > 64:
                raise ValueError("expected bounded source conclusion routes")
            parsed_routes = []
            for route in routes:
                _keys(route, ("when", "evidence"))
                when = route["when"]
                if not isinstance(when, dict) or not when or any(
                    key not in row["needs"] or value not in fields[key].values for key, value in when.items()
                ):
                    raise ValueError("unknown conclusion condition")
                if any(all(key not in prior["when"] or prior["when"][key] == value
                           for key, value in when.items()) for prior in parsed_routes):
                    raise ValueError("overlapping conclusion conditions")
                ref = route["evidence"]
                _keys(ref, ("document", "quote"))
                document, quote = (_text(ref[k]) for k in ("document", "quote"))
                if document not in docs or quote not in docs[document]:
                    raise ValueError("conclusion source not found")
                start = docs[document].index(quote)
                parsed_routes.append({"when": dict(when), "evidence": {
                    "document": document, "quote": quote, "start": start, "end": start + len(quote),
                }})
            topics.append(Topic(identifier, triggers, tuple(dict.fromkeys(row["needs"])),
                                conclusion, tuple(parsed_routes)))
        return cls(fields, tuple(topics))

    def select(self, question):
        found = [topic for topic in self.topics
                 if any(t.casefold() in question.casefold() for t in topic.triggers)]
        return found[0] if len(found) == 1 else None


@dataclass
class Issue:
    goal: str
    task_id: str = field(default_factory=lambda: secrets.token_hex(12))
    topic: Topic | None = None
    phase: str = "active"
    details: dict[str, str] = field(default_factory=dict)
    pending: ClarificationField | None = None
    fields: dict[str, ClarificationField] = field(default_factory=dict)
    supplements: list[str] = field(default_factory=list)
    continue_requested: bool = False

    def view(self):
        return {"task_id": self.task_id, "goal": self.goal, "phase": self.phase,
                "details": dict(self.details),
                "detail_labels": {key: f.label for key, f in self.fields.items()},
                "user_supplements": list(self.supplements),
                "pending_question": self.pending.question if self.pending else None,
                "clarification_basis": dict(self.pending.evidence) if self.pending else None}


def empty_view():
    return {"task_id": None, "goal": None, "phase": "idle", "details": {},
            "detail_labels": {}, "user_supplements": [],
            "pending_question": None, "clarification_basis": None}


def source_choice(sources):
    """Conservative default: recognize an explicit finite-choice request in cited text only."""
    for source in sources:
        if re.search(r"密码|验证码|密钥|信用卡|银行卡|password|secret|token", source.claim, re.IGNORECASE):
            continue
        match = re.search(r"请(?:先)?(?:说明|选择|告诉我)([^。；，、？?]{1,64}还是[^。；，、？?]{1,32})", source.claim)
        if not match:
            continue
        left, right = match.group(1).split("还是", 1)
        left = re.split(r"是|为|[:：]", left)[-1].strip()
        right = right.strip()
        if not left or not right or max(len(left), len(right)) > 24 or left == right:
            continue
        question = f"请说明是{left}还是{right}？"
        return ClarificationField("subject", "对象", question,
                                  {"a": (left,), "b": (right,)}, {
                                      "document": source.document, "quote": source.claim,
                                      "start": source.start, "end": source.end,
                                  })
    return None
