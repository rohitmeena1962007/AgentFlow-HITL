import re

_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "api_key",
        re.compile(r"\b(?:gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9]{16,}|xkeysib-[A-Za-z0-9\-]{16,})\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "card_number",
        re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
        "[REDACTED_CARD]",
    ),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Mask sensitive secrets/PII before sending user text to external LLM APIs."""
    redacted = text
    triggered: list[str] = []
    for label, pattern, replacement in _PATTERNS:
        if pattern.search(redacted):
            redacted = pattern.sub(replacement, redacted)
            triggered.append(label)
    return redacted, triggered


def redact_secrets(text: str) -> tuple[str, list[str]]:
    """Mask leaked API keys or payment cards inside outbound email drafts while preserving valid emails."""
    redacted = text
    triggered: list[str] = []
    for label, pattern, replacement in _PATTERNS:
        if label == "email":
            continue
        if pattern.search(redacted):
            redacted = pattern.sub(replacement, redacted)
            triggered.append(label)
    return redacted, triggered


def wrap_untrusted_context(context: str) -> str:
    """Isolate retrieved PDF/web chunks inside XML delimiters to mitigate prompt injection."""
    safe_ctx = context.replace("</untrusted_context>", "[/untrusted_context]")
    return f"<untrusted_context>\n{safe_ctx}\n</untrusted_context>"
