"""Rough token estimates for pre-flight budget checks.

Providers report exact usage after a call; before a call the gateway only needs
a conservative estimate to decide whether a request could breach a hard limit.
Four characters per token is a common rule of thumb for English text. It is not
a tokenizer and is never used for billing: settled spend always comes from
the provider's reported usage (or, for an interrupted stream, from this
estimate applied to the text actually delivered).
"""

from __future__ import annotations

import math
from collections.abc import Iterable

CHARS_PER_TOKEN = 4
PER_MESSAGE_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_prompt_tokens(contents: Iterable[str]) -> int:
    return sum(estimate_tokens(c) + PER_MESSAGE_OVERHEAD for c in contents)
