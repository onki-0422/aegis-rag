"""Optional TypeSafe Jev gate for retrieved policy sufficiency."""

import math
import re
import time
from collections.abc import Callable

from typesafe_sdk import Noul, RetryPolicy, TypeSafeClient, TypeSafeError

from aegisrag.baseline import GateDecision
from aegisrag.retrieval.lexical import Hit

QUESTION = (
    "Do the retrieved passages explicitly state the facts and applicable "
    "conditions needed to answer the customer's question?"
)
CRITERIA = {
    "true": "The passages state the requested facts and their applicable conditions.",
    "false": "The passages mention the topic but omit a requested fact or condition.",
}
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)\+\d[\d ()-]{6,}\d(?!\w)")
_URL_SECRET = re.compile(
    r"([?&](?:auth_token|access_token|api_key|token|key)=)[^&#\s)]+",
    re.IGNORECASE,
)


def _redact_contact(text: str) -> str:
    return _URL_SECRET.sub(
        r"\1[redacted]",
        _PHONE.sub("[phone redacted]", _EMAIL.sub("[email redacted]", text)),
    )


class JevEvidenceGate:
    """Jev judges evidence; code decides whether LangChain may generate."""

    def __init__(
        self,
        client_factory: Callable[[], TypeSafeClient] | None = None,
        *,
        model: str = "jev-1.14.0",
        max_passages: int = 4,
    ) -> None:
        if not 1 <= max_passages <= 4:
            raise ValueError("Jev gate supports one to four retrieved passages")
        self.client_factory = client_factory or (
            lambda: TypeSafeClient(retry=RetryPolicy(max_retries=0), timeout=5.0)
        )
        self.model = model
        self.max_passages = max_passages

    def payload(self, query: str, hits: list[Hit]) -> dict:
        """Expose the exact non-secret request fields for audit and replay."""
        return {
            "model": self.model,
            "state": {
                "customer_question": _redact_contact(query),
                "retrieved_passages": [
                    {
                        "chunk_id": hit.chunk.id,
                        "document": hit.chunk.document,
                        "text": _redact_contact(hit.chunk.text),
                    }
                    for hit in hits[: self.max_passages]
                ],
            },
            "questions": {
                "answerable": Noul(instructions=QUESTION, criteria=CRITERIA)
            },
        }

    def check(self, query: str, hits: list[Hit]) -> GateDecision:
        start = time.perf_counter()
        try:
            request = self.payload(query, hits)
            with self.client_factory() as client:
                response = client.system_one(
                    state=request["state"],
                    questions=request["questions"],
                    model=request["model"],
                    retry=RetryPolicy(max_retries=0),
                    timeout=5.0,
                )
            probability = response.nouls["answerable"].noul
            if not isinstance(probability, (int, float)) or not math.isfinite(
                probability
            ) or not 0 <= probability <= 1:
                raise ValueError("invalid Jev probability")
            if probability >= 0.7:
                outcome, reason = "allow", "jev_evidence_sufficient"
            elif probability <= 0.3:
                outcome, reason = "abstain", "jev_evidence_insufficient"
            else:
                outcome, reason = "abstain", "jev_evidence_uncertain"
            return GateDecision(
                outcome,
                reason,
                probability,
                response.usage.input_tokens,
                response.usage.output_tokens,
                response.model,
                (time.perf_counter() - start) * 1000,
            )
        except (TypeSafeError, TimeoutError, OSError, ValueError, TypeError, KeyError) as exc:
            return GateDecision(
                "fallback",
                "jev_unavailable",
                latency_ms=(time.perf_counter() - start) * 1000,
                error_type=type(exc).__name__,
            )
