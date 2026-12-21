"""Text cleaning shared by the Spark ETL job and the serving API.

The rules live here once, as (pattern, replacement) pairs. Spark applies them
with ``regexp_replace`` and serving applies them with ``re``; a test checks that
both give the same result, so the model never sees text at serving time that
was cleaned differently from its training data.
"""

from __future__ import annotations

import re

# Applied in order. Patterns use syntax that Java (Spark) and Python agree on.
CLEAN_RULES: list[tuple[str, str]] = [
    (r"<[^>]{0,200}>", " "),  # HTML tags
    (r"https?://\S+", " <url> "),
    (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", " <email> "),
    (r"\+?\d[\d ()-]{7,}\d", " <phone> "),
    (r"\s+", " "),
]

LABEL_ALIASES: dict[str, str] = {
    "billing": "billing",
    "billing issue": "billing",
    "account_access": "account_access",
    "account access": "account_access",
    "login": "account_access",
    "access": "account_access",
    "bug_report": "bug_report",
    "bug": "bug_report",
    "defect": "bug_report",
    "feature_request": "feature_request",
    "feature request": "feature_request",
    "feature": "feature_request",
    "idea": "feature_request",
    "shipping": "shipping",
    "delivery": "shipping",
}

MIN_TEXT_CHARS = 12
_COMPILED = [(re.compile(p), r) for p, r in CLEAN_RULES]


def clean_text(raw: str | None) -> str:
    """Lower-case, strip markup and personal details, collapse whitespace."""
    text = (raw or "").lower()
    for pattern, replacement in _COMPILED:
        text = pattern.sub(replacement, text)
    return text.strip()


def ticket_text(subject: str | None, body: str | None) -> str:
    """The model input for a ticket: subject and body joined, then cleaned."""
    return clean_text(f"{subject or ''} . {body or ''}").strip(" .")


def normalize_label(raw: str | None) -> str | None:
    if raw is None:
        return None
    return LABEL_ALIASES.get(raw.strip().lower())
