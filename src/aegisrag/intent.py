"""Typed, source-free intent decision port for the controlled workflow."""

import math
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, Protocol

from aegisrag.tracing import span

Intent = Literal["knowledge_qa", "order_status", "small_talk", "human_escalation", "unknown"]
FallbackReason = Literal["timeout", "provider_error", "invalid_result", "fallback_failed"]
_INTENTS = {"knowledge_qa", "order_status", "small_talk", "human_escalation", "unknown"}
_PROVIDER_ID = re.compile(r"[a-z][a-z0-9._-]{0,63}\Z")
_HUMAN = re.compile(r"\b(?:human|agent|representative)\b|人工|转接客服", re.IGNORECASE)
_ORDER = re.compile(r"\b(?:orders?|shipments?|packages?)\b|订单|物流", re.IGNORECASE)
_STATUS = re.compile(r"\b(?:status|tracking|track|where)\b|状态|查询|在哪", re.IGNORECASE)
_SMALL_TALK = re.compile(r"(?:hi|hello|hey|你好|您好|谢谢|thank you)[!！.。\s]*\Z", re.IGNORECASE)
_QUESTION = re.compile(
    r"[?？]|\b(?:what|when|where|why|how|can|could|does|do|is|are)\b"
    r"|什么|怎么|如何|多久|多少|是否|哪里|能否",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DecisionInput:
    """Immutable authorized request passed unchanged to later workflow steps."""

    principal: str
    workspace_id: str
    kb_id: str
    session_id: str
    question: str
    snapshot: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.principal, self.workspace_id, self.kb_id,
                             self.session_id, self.question, self.snapshot)):
            raise ValueError("decision input requires nonempty text fields")
        if len(self.question) > 512:
            raise ValueError("decision question exceeds 512 characters")


@dataclass(frozen=True)
class IntentDecision:
    """A confidence is a calibrated probability only with an explicit calibration ID."""

    schema_version: int
    intent: Intent
    confidence: float | None = None
    calibration_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported intent schema version")
        if self.intent not in _INTENTS:
            raise ValueError("unknown intent")
        if (self.confidence is None) != (self.calibration_id is None):
            raise ValueError("confidence requires a calibration identity")
        if self.confidence is not None:
            if (type(self.confidence) not in (int, float)
                    or not math.isfinite(self.confidence)
                    or not 0 <= self.confidence <= 1):
                raise ValueError("confidence must be a finite probability")
            if (not isinstance(self.calibration_id, str)
                    or not _PROVIDER_ID.fullmatch(self.calibration_id)):
                raise ValueError("invalid calibration identity")


class IntentProvider(Protocol):
    provider_id: str

    def classify(self, request: DecisionInput, *, deadline: float) -> IntentDecision: ...


class RulesIntentProvider:
    """Conservative key-free default; no uncalibrated score is emitted."""

    provider_id = "rules-v1"
    unmatched_intent: Intent = "unknown"

    def classify(self, request: DecisionInput, *, deadline: float) -> IntentDecision:
        if perf_counter() > deadline:
            raise TimeoutError("intent deadline elapsed")
        question = request.question.strip()
        if _HUMAN.search(question):
            intent: Intent = "human_escalation"
        elif _ORDER.search(question) and _STATUS.search(question):
            intent = "order_status"
        elif _SMALL_TALK.fullmatch(question):
            intent = "small_talk"
        elif _QUESTION.search(question):
            intent = "knowledge_qa"
        else:
            intent = self.unmatched_intent
        return IntentDecision(1, intent)


class KnowledgeFirstIntentProvider(RulesIntentProvider):
    """Try the selected knowledge base for open-ended user requests."""

    provider_id = "knowledge-first-v1"
    unmatched_intent: Intent = "knowledge_qa"


@dataclass(frozen=True)
class DecisionOutcome:
    request: DecisionInput
    decision: IntentDecision
    provider_id: str
    attempted_provider_id: str
    fallback_reason: FallbackReason | None = None

    def to_wire(self) -> dict:
        """Serialize only routing metadata, never the question or scope identifiers."""
        return {
            "schema_version": 1,
            "intent": self.decision.intent,
            "provider_id": self.provider_id,
            "attempted_provider_id": self.attempted_provider_id,
            "confidence": self.decision.confidence,
            "confidence_semantics": (
                "calibrated_probability" if self.decision.confidence is not None
                else "not_available"
            ),
            "calibration_id": self.decision.calibration_id,
            "fallback_reason": self.fallback_reason,
        }


class InvalidDecision(Exception):
    """A provider returned text or a value outside the finite intent contract."""


class DecisionEngine:
    """Use one provider with a rule fallback and a cooperative monotonic deadline."""

    def __init__(self, *, primary: IntentProvider | None = None,
                 fallback: IntentProvider | None = None, timeout_seconds: float = 2.0):
        if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
                or not 0 < timeout_seconds <= 30):
            raise ValueError("invalid intent timeout")
        self.fallback = fallback or RulesIntentProvider()
        self.primary = primary
        self.timeout_seconds = float(timeout_seconds)
        for provider in (self.fallback, self.primary):
            if provider is not None and (not isinstance(provider.provider_id, str)
                                         or not _PROVIDER_ID.fullmatch(provider.provider_id)):
                raise ValueError("invalid intent provider identity")

    def _call(self, provider: IntentProvider, request: DecisionInput) -> IntentDecision:
        with span("decision.provider"):
            deadline = perf_counter() + self.timeout_seconds
            decision = provider.classify(request, deadline=deadline)
            if perf_counter() > deadline:
                raise TimeoutError("intent deadline elapsed")
            if not isinstance(decision, IntentDecision):
                raise InvalidDecision("provider returned no intent decision")
            return decision

    def decide(self, request: DecisionInput) -> DecisionOutcome:
        if not isinstance(request, DecisionInput):
            raise TypeError("expected a decision input")
        attempted = self.primary or self.fallback
        reason: FallbackReason | None = None
        if self.primary is not None:
            try:
                decision = self._call(self.primary, request)
                return DecisionOutcome(request, decision, self.primary.provider_id,
                                       self.primary.provider_id)
            except TimeoutError:
                reason = "timeout"
            except InvalidDecision:
                reason = "invalid_result"
            except Exception:  # noqa: BLE001 - provider faults must not reach the workflow
                reason = "provider_error"
        try:
            decision = self._call(self.fallback, request)
            return DecisionOutcome(request, decision, self.fallback.provider_id,
                                   attempted.provider_id, reason)
        except Exception:  # noqa: BLE001 - a broken fallback fails closed
            return DecisionOutcome(request, IntentDecision(1, "unknown"),
                                   "decision-engine-v1", attempted.provider_id,
                                   "fallback_failed")
