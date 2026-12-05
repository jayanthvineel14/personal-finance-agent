"""PII redaction applied to every piece of text before it is sent to an LLM.

Covers email addresses, phone numbers and long digit runs that look like card or
bank account numbers. ISO dates and decimal amounts are left alone because the
model needs them to answer questions about spending.
"""

from __future__ import annotations

import re
from typing import Any

EMAIL_PLACEHOLDER = "[EMAIL]"
PHONE_PLACEHOLDER = "[PHONE]"
ACCOUNT_PLACEHOLDER = "[ACCOUNT_NUMBER]"

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_TOKENS = re.compile(
    r"""
    (?P<date>(?<!\d)\d{4}-\d{2}-\d{2}(?!\d))
    |(?P<decimal>(?<![\w.])-?\d+\.\d+(?![\w.]))
    |(?P<number>(?<![\w@])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d+(?:[\s.-]\d+)*(?![\w@]))
    """,
    re.VERBOSE,
)
_MIN_SENSITIVE_DIGITS = 7


def _replace_number(match: re.Match[str]) -> str:
    text = match.group(0)
    if match.lastgroup != "number":
        return text
    digits = re.sub(r"\D", "", text)
    if len(digits) < _MIN_SENSITIVE_DIGITS:
        return text
    # North American numbers: the area code never starts with 0 or 1.
    if (len(digits) == 10 and digits[0] >= "2") or (len(digits) == 11 and digits[0] == "1" and digits[1] >= "2"):
        return PHONE_PLACEHOLDER
    return ACCOUNT_PLACEHOLDER


def redact(text: str) -> str:
    """Return ``text`` with emails, phone numbers and account numbers masked."""
    without_emails = _EMAIL.sub(EMAIL_PLACEHOLDER, text)
    return _TOKENS.sub(_replace_number, without_emails)


def redact_data(value: Any) -> Any:
    """Redact every string inside a JSON-like structure, keeping the structure valid."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {key: redact_data(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [redact_data(item) for item in value]
    return value
