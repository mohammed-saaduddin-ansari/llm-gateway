"""Provider-neutral types.

The gateway speaks one small internal shape; each provider adapter translates
it to and from its own API. Errors are classified once, here, into three kinds,
because the retry/fallback loop only needs to know what to do next:

* ``TRANSIENT``   - worth retrying on the same target (429, 5xx, timeouts,
  connection resets), then falling back.
* ``UNAVAILABLE`` - this target will not work for this request, but another
  might (bad credentials, model not found, provider misconfigured). No retry;
  fall back straight away.
* ``CLIENT``      - the request itself is wrong (400, 413, 422). Every target
  would reject it, so it goes back to the caller without retry or fallback.
"""

from __future__ import annotations

import enum
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Protocol


class ErrorKind(enum.StrEnum):
    TRANSIENT = "transient"
    UNAVAILABLE = "unavailable"
    CLIENT = "client"


class ProviderError(Exception):
    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status_code = status_code
        self.retry_after_s = retry_after_s


def kind_for_status(status: int) -> ErrorKind:
    """Shared HTTP status classification for providers that expose a status code."""
    if status in (408, 409, 429) or status >= 500:
        return ErrorKind.TRANSIENT
    if status in (401, 403, 404):
        return ErrorKind.UNAVAILABLE
    return ErrorKind.CLIENT


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class ProviderRequest:
    model: str
    messages: tuple[Message, ...]
    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    stop: tuple[str, ...] = ()
    effort: str | None = None


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    finish_reason: str  # OpenAI vocabulary: stop | length | content_filter
    usage: Usage
    model: str  # the model that actually served the request
    # Request fields this provider cannot honour and did not send.
    dropped_params: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class StreamEnd:
    finish_reason: str
    usage: Usage
    model: str
    dropped_params: tuple[str, ...] = field(default_factory=tuple)


StreamChunk = TextDelta | StreamEnd


class Provider(Protocol):
    name: str

    async def complete(self, request: ProviderRequest) -> ProviderResponse: ...

    def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]:
        """An async generator: zero or more ``TextDelta`` then exactly one ``StreamEnd``.

        Raises ``ProviderError``. The caller enforces timeouts and may close the
        generator early (client disconnect), which must release the upstream connection.
        """
        ...
