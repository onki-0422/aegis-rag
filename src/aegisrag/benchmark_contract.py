"""Frozen, source-separated neutral benchmark dataset contract."""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from aegisrag.retrieval.lexical import Corpus

_INTENTS = {"knowledge_qa", "order_status", "small_talk", "human_escalation", "unknown"}
_SPLITS = {"development", "validation"}
_REASONS = {
    "order_status": {"mock_order_status", "order_unavailable"},
    "small_talk": {"small_talk"},
    "human_escalation": {"human_handoff_requested"},
    "unknown": {"needs_clarification"},
}


class DatasetError(ValueError):
    """A dataset no longer matches its versioned, reviewed fixture contract."""


@dataclass(frozen=True)
class BenchmarkDataset:
    manifest: dict
    documents: dict[str, str]
    cases: tuple[dict, ...]


def _child(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise DatasetError("invalid fixture path")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise DatasetError("fixture path unavailable")
    return path


def _hashed(path: Path, expected: str) -> bytes:
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise DatasetError("invalid fixture hash")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise DatasetError("fixture hash mismatch")
    return raw


def _case(row: dict, documents: dict[str, str]) -> None:
    if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
            or not re.fullmatch(r"(?:DEV|VAL)-[QOSHU][0-9]{2}", row["id"])
            or row.get("split") not in _SPLITS or row.get("intent") not in _INTENTS
            or not isinstance(row.get("question"), str)
            or not 1 <= len(row["question"].strip()) <= 512
            or row.get("expected_status") not in {"answered", "abstained"}):
        raise DatasetError("invalid benchmark case")
    prefix = "DEV" if row["split"] == "development" else "VAL"
    if not row["id"].startswith(prefix + "-"):
        raise DatasetError("case split identity mismatch")
    intent = row["intent"]
    if intent == "knowledge_qa":
        if set(row) - {"id", "split", "intent", "question", "expected_status", "support"}:
            raise DatasetError("unexpected QA reference field")
        support = row.get("support")
        if (row["expected_status"] == "answered") != (support is not None):
            raise DatasetError("QA support/status mismatch")
        if support is not None:
            if not isinstance(support, dict) or set(support) != {
                    "document", "quote", "start", "end"}:
                raise DatasetError("invalid support reference")
            text = documents.get(support["document"])
            start, end = support["start"], support["end"]
            if (text is None or type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(text)
                    or not isinstance(support["quote"], str)
                    or text[start:end] != support["quote"]):
                raise DatasetError("source support offset mismatch")
    else:
        allowed = {"id", "split", "intent", "question", "expected_status",
                   "expected_reason", "order_id", "order_status"}
        if set(row) - allowed or row.get("expected_reason") not in _REASONS[intent]:
            raise DatasetError("invalid task reference")
        if intent == "order_status":
            if not isinstance(row.get("order_id"), str) or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9-]{2,31}", row["order_id"]):
                raise DatasetError("invalid order reference")
            if row["expected_status"] == "answered":
                if row.get("order_status") not in {"pending", "in_transit", "delivered"}:
                    raise DatasetError("invalid order status reference")
            elif "order_status" in row:
                raise DatasetError("unavailable order must not have a status")
        elif "order_id" in row or "order_status" in row:
            raise DatasetError("non-order case has order reference")


def load_dataset(root: Path) -> BenchmarkDataset:
    """Reject drift or leakage before running a provider against any case."""
    root = Path(root).resolve()
    try:
        manifest = json.loads(_child(root, "manifest.json").read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
                or manifest["schema_version"] != 1
                or manifest.get("dataset_id") != "neutral-benchmark-v1"
                or manifest.get("license") != "MIT"
                or manifest.get("origin") != "original synthetic fixture authored in this repository"
                or manifest.get("review") != {"reviewer_kind": "agent", "passes": [
                    "label-and-expected-outcome", "exact-source-support-and-split"],
                    "independent_human_review": False}):
            raise DatasetError("invalid benchmark provenance")
        if manifest.get("rubric_path") != "rubric.md":
            raise DatasetError("reference rubric must stay outside index root")
        _hashed(_child(root, "rubric.md"), manifest.get("rubric_sha256"))
        entries = manifest.get("corpus")
        if not isinstance(entries, list) or len(entries) != 3:
            raise DatasetError("invalid corpus manifest")
        documents = {}
        listed = set()
        for entry in entries:
            name = entry["path"]
            if (not isinstance(name, str) or not re.fullmatch(r"corpus/[a-z_]+\.md", name)
                    or name in listed):
                raise DatasetError("invalid corpus path")
            listed.add(name)
            raw = _hashed(_child(root, name), entry["sha256"])
            text = raw.decode("utf-8")
            if "\r" in text or unicodedata.normalize("NFC", text) != text or not text.strip():
                raise DatasetError("corpus must be normalized UTF-8")
            documents[Path(name).name] = text
        actual = {path.relative_to(root).as_posix() for path in (root / "corpus").rglob("*")
                  if path.is_file()}
        if actual != listed:
            raise DatasetError("corpus file list mismatch")
        cases_path = manifest.get("cases_path")
        if cases_path != "cases.jsonl" or cases_path in listed:
            raise DatasetError("reference cases must stay outside index root")
        raw_cases = _hashed(_child(root, cases_path), manifest.get("cases_sha256"))
        cases = tuple(json.loads(line) for line in raw_cases.decode("utf-8").splitlines())
        ids, questions = set(), set()
        counts = Counter()
        by_split: dict[str, set[str]] = {split: set() for split in _SPLITS}
        for row in cases:
            _case(row, documents)
            if row["id"] in ids or row["question"] in questions:
                raise DatasetError("duplicate benchmark case")
            ids.add(row["id"])
            questions.add(row["question"])
            counts[row["split"]] += 1
            by_split[row["split"]].add(row["intent"])
        if (dict(counts) != manifest.get("split_counts")
                or any(intents != _INTENTS for intents in by_split.values())):
            raise DatasetError("split or intent coverage mismatch")
        if Corpus.build(documents).snapshot != manifest.get("snapshot"):
            raise DatasetError("corpus snapshot mismatch")
        if manifest.get("settings") != {
                "intent_provider": "rules-v1", "retrieval_strategy": "lexical",
                "retrieval_k": 4, "generator": "grounded-missing-model-extractive",
                "repeat_count": 2, "order_fixture": {
                    "ORD-1001": "in_transit", "ORD-1002": "delivered"}}:
            raise DatasetError("unsupported benchmark settings")
        return BenchmarkDataset(manifest, documents, cases)
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError, OSError) as exc:
        raise DatasetError("invalid benchmark fixture") from exc
