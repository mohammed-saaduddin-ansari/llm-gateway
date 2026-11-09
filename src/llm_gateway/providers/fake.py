"""A deterministic provider for tests, CI and the offline demo.

Same input, same output, no network. Failure injection is explicit: from
config (``fail_with``, ``fail_first``, ``latency_ms``) or, in tests, from a
per-call ``script`` and ``stream_fail_after``. It exercises the gateway's
plumbing (routing, retries, fallback, budgets, caching, streaming); it says
nothing about model quality.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncGenerator, Iterable

from llm_gateway.config import ErrorMode
from llm_gateway.providers.base import (
    ErrorKind,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamChunk,
    StreamEnd,
    TextDelta,
    Usage,
)
from llm_gateway.tokens import estimate_prompt_tokens, estimate_tokens

_ERRORS: dict[str, tuple[ErrorKind, int | None, str]] = {
    "server_error": (ErrorKind.TRANSIENT, 503, "fake upstream returned 503"),
    "rate_limit": (ErrorKind.TRANSIENT, 429, "fake upstream rate limited the request"),
    "timeout": (ErrorKind.TRANSIENT, None, "fake upstream timed out"),
    "bad_request": (ErrorKind.CLIENT, 400, "fake upstream rejected the request"),
    "auth": (ErrorKind.UNAVAILABLE, 401, "fake upstream rejected the credentials"),
}


def make_error(mode: str, retry_after_s: float | None = None) -> ProviderError:
    kind, status, message = _ERRORS[mode]
    return ProviderError(kind, message, status_code=status, retry_after_s=retry_after_s)


class FakeProvider:
    def __init__(
        self,
        name: str = "fake",
        *,
        fail_with: ErrorMode | None = None,
        fail_first: int | None = None,
        latency_ms: int = 0,
        script: Iterable[str | None] | None = None,
        stream_fail_after: int | None = None,
    ) -> None:
        self.name = name
        self.fail_with = fail_with
        self.fail_first = fail_first
        self.latency_s = latency_ms / 1000
        # Each entry is consumed by one call: an error mode, or None for success.
        self.script: deque[str | None] = deque(script or ())
        self.stream_fail_after = stream_fail_after
        self.calls = 0
        self.requests: list[ProviderRequest] = []

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self.script:
            mode = self.script.popleft()
            if mode is not None:
                raise make_error(mode)
            return
        if self.fail_with is None:
            return
        if self.fail_first is None or self.calls <= self.fail_first:
            raise make_error(self.fail_with)

    @staticmethod
    def reply_text(request: ProviderRequest) -> str:
        last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        snippet = " ".join(last_user.split())[:200]
        return f"Fake reply from {request.model}. You said: {snippet}"

    def _shape(self, request: ProviderRequest) -> tuple[str, str, Usage]:
        text = self.reply_text(request)
        finish = "stop"
        limit_chars = request.max_tokens * 4
        if len(text) > limit_chars:
            text, finish = text[:limit_chars], "length"
        usage = Usage(
            input_tokens=estimate_prompt_tokens(m.content for m in request.messages),
            output_tokens=estimate_tokens(text),
        )
        return text, finish, usage

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        self._maybe_fail()
        text, finish, usage = self._shape(request)
        return ProviderResponse(text=text, finish_reason=finish, usage=usage, model=request.model)

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]:
        self.requests.append(request)
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        self._maybe_fail()
        text, finish, usage = self._shape(request)
        words = text.split(" ")
        for i, word in enumerate(words):
            if self.stream_fail_after is not None and i >= self.stream_fail_after:
                raise make_error("server_error")
            yield TextDelta(word if i == 0 else " " + word)
            await asyncio.sleep(0)
        yield StreamEnd(finish_reason=finish, usage=usage, model=request.model)
