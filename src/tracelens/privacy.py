"""Redaction helpers for protecting trace content before persistence."""

from __future__ import annotations

import re
from typing import Any

from tracelens.config import TraceLensConfig
from tracelens.schema import Trace

_REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(r"\bAIza[\w-]{35}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{12,}\b"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|secret|password)"
        r"\b\s*[:=]\s*[^\s,;]+"
    ),
)
# Structured payloads carry secrets as {"password": "..."}, which the text
# patterns above cannot see because key and value are separate strings.
_SENSITIVE_KEYS = frozenset(
    {
        "apikey",
        "accesstoken",
        "refreshtoken",
        "authtoken",
        "authorization",
        "clientsecret",
        "secret",
        "secretkey",
        "password",
        "passwd",
        "privatekey",
        "token",
    }
)
_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)


def redact_text(value: str, config: TraceLensConfig) -> str:
    """Remove common secrets and email addresses from a text value."""
    if not config.redact_sensitive_data:
        return value

    redacted = value
    for pattern in _REDACTION_PATTERNS:
        redacted = pattern.sub(config.redaction_replacement, redacted)
    return _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", redacted)


def _is_sensitive_key(key: Any) -> bool:
    return re.sub(r"[^a-z]", "", str(key).lower()) in _SENSITIVE_KEYS


def redact_value(value: Any, config: TraceLensConfig) -> Any:
    """Recursively redact strings, and values under secret-like keys."""
    if not config.redact_sensitive_data:
        return value
    if isinstance(value, str):
        return redact_text(value, config)
    if isinstance(value, dict):
        return {
            str(key): (
                config.redaction_replacement
                if item is not None and _is_sensitive_key(key)
                else redact_value(item, config)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item, config) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item, config) for item in value)
    return value


def redact_trace(trace: Trace, config: TraceLensConfig) -> Trace:
    """Return a validated copy of ``trace`` with sensitive text redacted."""
    if not config.redact_sensitive_data:
        return trace
    return Trace.model_validate(redact_value(trace.model_dump(), config))
