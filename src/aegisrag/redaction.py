"""Mask common private data in diagnostic text."""

import re

_SECRET_URL = re.compile(
    r"https?://[^\s]*[?&](?:auth_token|access_token|api_key|token|key)=[^\s]*",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"(?<![\w.])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)")


def redact(text: str) -> str:
    text = _SECRET_URL.sub("[REDACTED_URL]", text)
    text = _EMAIL.sub("[REDACTED_EMAIL]", text)
    return _PHONE.sub("[REDACTED_PHONE]", text)
