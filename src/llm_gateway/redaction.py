"""Regex-based redaction of secrets and common PII.

Used in two places (see README, "Where redaction happens"):

* always, on anything written to logs: prompt and response previews and
  provider error messages (providers sometimes echo input back in errors);
* optionally, on the outbound prompt, for teams with ``redact_outbound: true``,
  so the data never reaches the provider at all.

Spans and metrics never carry prompt or response text, so they need no redaction.

This is best-effort pattern matching, not a DLP product. It catches well-formed
keys, tokens, emails, card numbers (Luhn-checked to cut false positives),
international phone numbers written with a leading ``+`` and IPv4 addresses.
It will miss names, postal addresses, free-text identifiers and secrets with
no recognisable shape. Rules run in order; secrets go first so that, for
example, an email inside a connection string is reported as the secret.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass


def _luhn_ok(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    # Optional check on the matched text; a False result leaves the match alone.
    validate: Callable[[str], bool] | None = None
    # Keep this capture group (e.g. the "password=" prefix) in the output.
    keep_group: int | None = None


RULES: tuple[Rule, ...] = (
    Rule(
        "private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"),
    ),
    Rule("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
    Rule("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}")),
    Rule("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    Rule("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    Rule("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    Rule("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}")),
    Rule("bearer_token", re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{16,}"), keep_group=1),
    Rule(
        "credential_assignment",
        re.compile(
            r"(?i)\b((?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*)"
            r"[\"']?[^\s\"',;]+"
        ),
        keep_group=1,
    ),
    Rule("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    Rule("card_number", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), validate=_luhn_ok),
    Rule("phone", re.compile(r"(?<![\w+])\+\d{1,3}(?:[\s.-]?\(?\d{1,4}\)?){2,5}(?!\w)")),
    Rule(
        "ipv4",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
)


def redact(text: str, rules: tuple[Rule, ...] = RULES) -> tuple[str, Counter[str]]:
    """Return the redacted text and how many matches each rule replaced."""
    counts: Counter[str] = Counter()
    for rule in rules:

        def replace(match: re.Match[str], rule: Rule = rule) -> str:
            if rule.validate is not None and not rule.validate(match.group(0)):
                return match.group(0)
            counts[rule.name] += 1
            prefix = match.group(rule.keep_group) if rule.keep_group is not None else ""
            return f"{prefix}[REDACTED:{rule.name}]"

        text = rule.pattern.sub(replace, text)
    return text, counts


def redact_text(text: str) -> str:
    return redact(text)[0]


def preview(text: str, max_chars: int) -> str:
    """Redact first, then truncate, so truncation can never split a secret in half."""
    redacted = redact_text(text)
    if len(redacted) <= max_chars:
        return redacted
    return redacted[:max_chars] + f"...[+{len(redacted) - max_chars} chars]"
