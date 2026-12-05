"""Versioned user context, kept separate from source-backed evidence."""

from dataclasses import dataclass, replace
from uuid import uuid4


def _text(value, limit, *, empty=False):
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        raise ValueError("invalid conversation-state text")
    return value


@dataclass(frozen=True)
class UserConstraint:
    name: str
    value: str
    quote: str

    def __post_init__(self):
        _text(self.name, 64)
        _text(self.value, 80)
        _text(self.quote, 160)
        if self.value not in self.quote:
            raise ValueError("constraint value must occur in the user quote")

    def to_wire(self):
        return {"name": self.name, "value": self.value, "quote": self.quote}

    @classmethod
    def from_wire(cls, value):
        if not isinstance(value, dict) or set(value) != {"name", "value", "quote"}:
            raise ValueError("invalid user constraint")
        return cls(**value)


@dataclass(frozen=True)
class ConversationState:
    goal: str = ""
    objects: tuple[str, ...] = ()
    user_constraints: tuple[UserConstraint, ...] = ()
    pending_choice: str | None = None
    evidence_ids: tuple[str, ...] = ()
    topic_id: str = ""

    def __post_init__(self):
        _text(self.goal, 240, empty=True)
        if not isinstance(self.objects, tuple) or len(self.objects) > 4:
            raise ValueError("invalid conversation objects")
        for value in self.objects:
            _text(value, 80)
        if (not isinstance(self.user_constraints, tuple) or len(self.user_constraints) > 4
                or any(not isinstance(c, UserConstraint) for c in self.user_constraints)
                or len({c.name.casefold() for c in self.user_constraints}) != len(self.user_constraints)):
            raise ValueError("invalid conversation constraints")
        if self.pending_choice is not None:
            _text(self.pending_choice, 240)
        if not isinstance(self.evidence_ids, tuple) or len(self.evidence_ids) > 4:
            raise ValueError("invalid conversation evidence references")
        for value in self.evidence_ids:
            _text(value, 128)
        _text(self.topic_id, 32, empty=True)

    def user_context(self):
        return {"goal": self.goal, "objects": list(self.objects),
                "user_constraints": [c.to_wire() for c in self.user_constraints],
                "pending_choice": self.pending_choice}

    def to_wire(self):
        return {**self.user_context(), "schema_version": 1, "topic_id": self.topic_id,
                "evidence_ids": list(self.evidence_ids)}

    @classmethod
    def from_wire(cls, value):
        keys = {"schema_version", "goal", "objects", "user_constraints", "pending_choice", "evidence_ids"}
        if (not isinstance(value, dict) or set(value) not in (keys, keys | {"topic_id"})
                or type(value["schema_version"]) is not int or value["schema_version"] != 1
                or any(not isinstance(value[k], list)
                       for k in ("objects", "user_constraints", "evidence_ids"))):
            raise ValueError("invalid stored conversation state")
        return cls(value["goal"], tuple(value["objects"]),
                   tuple(UserConstraint.from_wire(c) for c in value["user_constraints"]),
                   value["pending_choice"], tuple(value["evidence_ids"]), value.get("topic_id", ""))

    def propose(self, value, question: str, earlier_questions: tuple[str, ...]):
        if (not isinstance(value, dict) or set(value) != {"topic", "goal", "objects", "constraints"}
                or value["topic"] not in {"continue", "new"}
                or not isinstance(value["constraints"], list)):
            raise ValueError("invalid proposed conversation state")
        allowed = (question,) if value["topic"] == "new" else (
            question, *earlier_questions, *(c.quote for c in self.user_constraints))
        constraints = tuple(UserConstraint.from_wire(c) for c in value["constraints"])
        if value["topic"] == "new":
            # Discard known old conditions that were copied into an unrelated new request.
            constraints = tuple(c for c in constraints
                                if c not in self.user_constraints or c.quote in question)
        if any(not any(c.quote in user_text for user_text in allowed) for c in constraints):
            raise ValueError("constraint quote was not supplied by the user")
        _text(value["goal"], 240)
        topic_id = uuid4().hex if value["topic"] == "new" else self.topic_id or uuid4().hex
        selection = value["objects"]
        if selection is None:
            objects = self.objects if value["topic"] == "continue" else ()
        elif isinstance(selection, dict):
            if set(selection) != {"quote", "names"} or not isinstance(selection["names"], list):
                raise ValueError("invalid object selection")
            quote = _text(selection["quote"], 512)
            if quote not in question:
                raise ValueError("selection quote must come from the current user turn")
            objects = tuple(selection["names"])
        elif isinstance(selection, list):
            objects = tuple(selection)  # Original complete-state proposals from embedded adapters.
        else:
            raise ValueError("invalid object selection")
        evidence = self.evidence_ids if value["topic"] == "continue" and objects == self.objects else ()
        return ConversationState(value["goal"], objects, constraints,
                                 evidence_ids=evidence, topic_id=topic_id)

    def completed(self, reason: str, message: str, evidence_ids: tuple[str, ...]):
        return replace(self, pending_choice=message[:240] if reason == "needs_clarification" else None,
                       evidence_ids=tuple(dict.fromkeys(evidence_ids)))

    def shares_context(self, previous):
        if self.topic_id != previous.topic_id:
            return False
        current = {name.casefold() for name in self.objects}
        prior = {name.casefold() for name in previous.objects}
        return not current or not prior or not current.isdisjoint(prior)
