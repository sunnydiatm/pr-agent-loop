"""Hide values that look like credentials before text leaves this machine."""

from __future__ import annotations

import re
from typing import Any

# Only formats that are recognisable by themselves. Guessing from names such as
# "password" would hide ordinary code that the reviewer needs to see.
_PATTERNS = (
    (
        "private key",
        # The body may carry diff markers and line numbers, or be JSON-escaped.
        # A key cut off by the end of the text has no END line.
        (
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
            r"(?:[\w\s+/=|\\\"',:.-]{40,20000}?-----END [A-Z ]*PRIVATE KEY-----"
            r"|(?:[\s\d|+\\nrt\"',-]{0,40}[A-Za-z0-9+/=]{40,})+)"
        ),
    ),
    ("GitHub token", r"gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,}"),
    ("AWS key", r"(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Za-z])"),
    ("Slack token", r"xox[abeprs]-[A-Za-z0-9-]{20,}"),
    ("Google API key", r"AIza[0-9A-Za-z_-]{35}"),
    ("Stripe key", r"[rs]k_live_[0-9A-Za-z]{16,}"),
    ("Groq key", r"gsk_[A-Za-z0-9]{40,}"),
    (
        # OpenAI, Anthropic and OpenRouter. Needs a digit, so that names such as
        # "sk-loading-spinner-container" are left alone.
        "API key",
        (
            r"(?:(?<![A-Za-z0-9_-])|(?<=\\[nrt]))"
            r"sk-(?=[A-Za-z_-]*\d)[A-Za-z0-9_-]{20,}"
        ),
    ),
)
_SECRET = re.compile(
    "|".join(f"(?P<p{i}>{pattern})" for i, (_, pattern) in enumerate(_PATTERNS))
)
_NUMBERED = re.compile(
    r"\[HIDDEN (?:" + "|".join(label for label, _ in _PATTERNS) + r") \d+\]"
)


def _label(match: re.Match[str]) -> str:
    return _PATTERNS[int(match.lastgroup[1:])][0]  # type: ignore[index]


def hide_secrets(text: str) -> tuple[str, int]:
    """Replace secrets with a description, and count them."""
    return _SECRET.subn(lambda match: f"[HIDDEN {_label(match)}]", text)


def hide_restorably(text: str) -> tuple[str, dict[str, str]]:
    """Replace each secret with its own placeholder, and return what each hides."""
    placeholders: dict[str, str] = {}

    def replace(match: re.Match[str]) -> str:
        secret = match.group()
        if secret not in placeholders:
            placeholders[secret] = (
                f"[HIDDEN {_label(match)} {len(placeholders) + 1}]"
            )
        return placeholders[secret]

    hidden = _SECRET.sub(replace, text)
    return hidden, {name: secret for secret, name in placeholders.items()}


def restore_secrets(value: Any, hidden: dict[str, str]) -> Any:
    """Put secrets back into every string of a decoded JSON reply.

    Raises RuntimeError for a placeholder that was never issued, because
    writing it to a file would destroy the original value.
    """
    if isinstance(value, dict):
        return {key: restore_secrets(item, hidden) for key, item in value.items()}
    if isinstance(value, list):
        return [restore_secrets(item, hidden) for item in value]
    if not isinstance(value, str) or not hidden:
        return value

    def restore(match: re.Match[str]) -> str:
        if match.group() not in hidden:
            raise RuntimeError(
                f"LLM returned an unknown placeholder: {match.group()}"
            )
        return hidden[match.group()]

    return _NUMBERED.sub(restore, value)
