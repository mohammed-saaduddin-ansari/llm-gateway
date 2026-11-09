"""Claude via the official ``anthropic`` Python SDK.

Translation notes:

* OpenAI-style ``system`` messages are hoisted into the Messages API ``system``
  field; consecutive turns with the same role are merged.
* ``temperature`` and ``top_p`` are not sent. The SDK this gateway pins
  (``anthropic`` 2.x, API version 2026-10-21) rejects sampling parameters on
  every model, so they are reported back as dropped rather than causing a 400.
* SDK retries are switched off (``max_retries=0``). The gateway owns retries,
  backoff and fallback; letting both layers retry would multiply attempts.
* For models that support it, the server-side refusal fallback
  (``fallbacks="default"``) is sent unless the provider config turns it off.
  When it fires, ``response.model`` names the model that served the request,
  and cost is attributed to that model.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

import anthropic
from anthropic import AsyncAnthropic

from llm_gateway.providers.base import (
    ErrorKind,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamChunk,
    StreamEnd,
    TextDelta,
    Usage,
    kind_for_status,
)

FALLBACK_MODELS = frozenset(
    {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5"}
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
    "tool_use": "tool_calls",
}


def build_params(request: ProviderRequest) -> tuple[dict[str, Any], tuple[str, ...]]:
    system_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for message in request.messages:
        if message.role == "system":
            system_parts.append(message.content)
        elif turns and turns[-1]["role"] == message.role:
            turns[-1]["content"] += "\n\n" + message.content
        else:
            turns.append({"role": message.role, "content": message.content})

    params: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": turns,
    }
    if system_parts:
        params["system"] = "\n\n".join(system_parts)
    if request.stop:
        params["stop_sequences"] = list(request.stop)
    if request.effort:
        params["output_config"] = {"effort": request.effort}

    dropped = tuple(
        name
        for name, value in (("temperature", request.temperature), ("top_p", request.top_p))
        if value is not None
    )
    return params, dropped


def _retry_after(exc: anthropic.APIStatusError) -> float | None:
    value = exc.response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # HTTP-date form; not worth parsing for a backoff hint


def map_error(exc: Exception) -> ProviderError:
    # Order matters: APITimeoutError subclasses APIConnectionError.
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError(ErrorKind.TRANSIENT, "anthropic request timed out")
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError(ErrorKind.TRANSIENT, "could not reach the Anthropic API")
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        return ProviderError(
            kind_for_status(status),
            f"anthropic returned HTTP {status}: {exc.message}",
            status_code=status,
            retry_after_s=_retry_after(exc),
        )
    return ProviderError(ErrorKind.UNAVAILABLE, f"anthropic client error: {type(exc).__name__}")


def _usage(raw: Any) -> Usage:
    return Usage(
        input_tokens=raw.input_tokens or 0,
        output_tokens=raw.output_tokens or 0,
        cache_read_tokens=getattr(raw, "cache_read_input_tokens", None) or 0,
        cache_write_tokens=getattr(raw, "cache_creation_input_tokens", None) or 0,
    )


def _text(content: Any) -> str:
    return "".join(block.text for block in content if block.type == "text")


class AnthropicProvider:
    def __init__(
        self,
        name: str,
        *,
        timeout_s: float,
        refusal_fallback: str = "default",
        client: AsyncAnthropic | None = None,
    ) -> None:
        self.name = name
        self.refusal_fallback = refusal_fallback
        # Credentials are resolved by the SDK (ANTHROPIC_API_KEY and friends), never passed here.
        self._client = client or AsyncAnthropic(timeout=timeout_s, max_retries=0)

    def _use_fallback(self, model: str) -> bool:
        return self.refusal_fallback == "default" and model in FALLBACK_MODELS

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        params, dropped = build_params(request)
        try:
            if self._use_fallback(request.model):
                response: Any = await self._client.beta.messages.create(
                    **params, betas=[FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = await self._client.messages.create(**params)
        except anthropic.AnthropicError as exc:
            raise map_error(exc) from exc
        return ProviderResponse(
            text=_text(response.content),
            finish_reason=_FINISH.get(response.stop_reason or "", "stop"),
            usage=_usage(response.usage),
            model=response.model,
            dropped_params=dropped,
        )

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]:
        params, dropped = build_params(request)
        manager: Any
        if self._use_fallback(request.model):
            manager = self._client.beta.messages.stream(
                **params, betas=[FALLBACK_BETA], fallbacks="default"
            )
        else:
            manager = self._client.messages.stream(**params)
        try:
            async with manager as stream:
                async for text in stream.text_stream:
                    yield TextDelta(text)
                final = await stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise map_error(exc) from exc
        yield StreamEnd(
            finish_reason=_FINISH.get(final.stop_reason or "", "stop"),
            usage=_usage(final.usage),
            model=final.model,
            dropped_params=dropped,
        )
