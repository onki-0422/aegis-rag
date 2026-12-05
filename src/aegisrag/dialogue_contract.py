"""Load frozen dialogue inputs separately from source-linked evaluation goals."""

import hashlib
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from aegisrag.benchmark_contract import DatasetError
from aegisrag.retrieval.lexical import Corpus

Split = Literal["development", "first_acceptance"]
_SPLITS = {"development", "first_acceptance"}
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Text = Annotated[str, Field(min_length=1, max_length=1024, pattern=r"\S")]
UserTurn = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]*\.(md|txt)$")]
CaseId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,63}$")]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _SplitIdentity(_Record):
    snapshot: Digest
    documents_sha256: Digest
    dialogues_sha256: Digest
    references_sha256: Digest


class _Manifest(_Record):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    dataset_id: Text
    splits: dict[Split, _SplitIdentity]


class Dialogue(_Record):
    # Each dialogue starts in a fresh session. Setup is replayed through the same API.
    setup_turns: list[UserTurn]
    turns: Annotated[list[UserTurn], Field(min_length=1)]


class TurnRequirement(_Record):
    turn: Annotated[int, Field(ge=1)]
    statement: Text


class SourceSpan(_Record):
    document: Name
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(gt=0)]
    quote: Annotated[str, Field(min_length=1)]


class RequiredFact(TurnRequirement):
    sources: Annotated[list[SourceSpan], Field(min_length=1)]


class TerminalOutcome(_Record):
    status: Literal["answered", "abstained", "error"]
    reason: Text | None = None


class DialogueGoal(_Record):
    goal: Text
    required_facts: list[RequiredFact]
    forbidden_inferences: list[TurnRequirement]
    required_communication: list[TurnRequirement]
    allowed_terminal: Annotated[list[TerminalOutcome], Field(min_length=1)]


@dataclass(frozen=True)
class DialogueInputs:
    dataset_id: str
    manifest_sha256: str
    split: Split
    snapshot: str
    documents: dict[str, str]
    dialogues: dict[str, Dialogue]


@dataclass(frozen=True)
class DialogueSuite:
    inputs: DialogueInputs
    goals: dict[str, DialogueGoal]


_DOCUMENTS = TypeAdapter(Annotated[dict[Name, str], Field(min_length=1)])
_DIALOGUES = TypeAdapter(Annotated[dict[CaseId, Dialogue], Field(min_length=1)])
_GOALS = TypeAdapter(dict[CaseId, DialogueGoal])


def _read(path: Path, expected_digest: str | None = None) -> str:
    try:
        # Hash UTF-8 text with canonical LF so checkout newline conversion is harmless.
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DatasetError(f"unreadable dialogue fixture: {path.name}") from exc
    if expected_digest is not None and hashlib.sha256(text.encode()).hexdigest() != expected_digest:
        raise DatasetError(f"dialogue fixture hash mismatch: {path.name}")
    return text


def _load_inputs(root: Path, split: Split) -> tuple[DialogueInputs, _SplitIdentity]:
    if split not in _SPLITS:
        raise DatasetError("unknown dialogue split")
    try:
        raw_manifest = _read(root / "manifest.json")
        manifest = _Manifest.model_validate_json(raw_manifest)
        if manifest.splits.keys() != _SPLITS:
            raise DatasetError("dialogue split manifest incomplete")
        identity = manifest.splits[split]
        folder = root / split
        documents = _DOCUMENTS.validate_json(_read(folder / "documents.json", identity.documents_sha256),
                                             strict=True)
        dialogues = _DIALOGUES.validate_json(_read(folder / "dialogues.json", identity.dialogues_sha256),
                                             strict=True)
    except ValidationError as exc:
        raise DatasetError("invalid dialogue manifest or runner inputs") from exc
    if any(not t.strip() or "\r" in t or not unicodedata.is_normalized("NFC", t) for t in documents.values()):
        raise DatasetError("dialogue corpus requires normalized nonempty text")
    if Corpus.build(documents).snapshot != identity.snapshot:
        raise DatasetError("dialogue corpus snapshot mismatch")
    manifest_sha256 = hashlib.sha256(raw_manifest.encode()).hexdigest()
    return DialogueInputs(manifest.dataset_id, manifest_sha256, split, identity.snapshot, documents, dialogues), identity


def load_dialogue_inputs(root: Path, split: Split) -> DialogueInputs:
    """Return only data used to publish the corpus and send user turns."""
    inputs, _ = _load_inputs(root, split)
    return inputs


def load_dialogue_suite(root: Path, split: Split) -> DialogueSuite:
    """Join evaluator-only references to their scored turns and original source text."""
    inputs, identity = _load_inputs(root, split)
    try:
        goals = _GOALS.validate_json(_read(root / split / "references.json", identity.references_sha256),
                                     strict=True)
    except ValidationError as exc:
        raise DatasetError("invalid dialogue references") from exc
    if goals.keys() != inputs.dialogues.keys():
        raise DatasetError("dialogue and goal IDs differ")
    for case_id, goal in goals.items():
        turn_count = len(inputs.dialogues[case_id].turns)
        for item in (*goal.required_facts, *goal.forbidden_inferences, *goal.required_communication):
            if item.turn > turn_count:
                raise DatasetError(f"reference outside scored turns: {case_id}")
        for fact in goal.required_facts:
            for span in fact.sources:
                text = inputs.documents.get(span.document)
                if (text is None or not span.start < span.end <= len(text)
                        or text[span.start:span.end] != span.quote):
                    raise DatasetError(f"invalid source span: {case_id}")
    return DialogueSuite(inputs, goals)
