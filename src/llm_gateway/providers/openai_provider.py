"""OpenAI Chat Completions via the official ``openai`` SDK (optional extra).

Install with ``pip install 'llm-gateway[openai]'``. ``base_url`` lets the same
adapter talk to any server that implements the Chat Completions API (for
example a self-hosted inference server), which is the main reason it exists.

SDK retries are off for the same reason as the Anthropic adapter: the gateway
owns retries and fallback.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from typing import Any

import openai
from openai import AsyncOpenAI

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


def build_params(request: ProviderRequest) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": request.model,
        "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        "max_completion_tokens": request.max_tokens,
    }
    if request.temperature is not None:
        params["temperature"] = request.temperature
    if request.top_p is not None:
        params["top_p"] = request.top_p
    if request.stop:
        params["stop"] = list(request.stop)
    return params


def map_error(exc: Exception) -> ProviderError:
    if isinstance(exc, openai.APITimeoutError):
        return ProviderError(ErrorKind.TRANSIENT, "openai request timed out")
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError(ErrorKind.TRANSIENT, "could not reach the OpenAI-compatible API")
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        retry_after: float | None = None
        header = exc.response.headers.get("retry-after")
        if header is not None:
            try:
                retry_after = max(0.0, float(header))
            except ValueError:
                retry_after = None
        return ProviderError(
            kind_for_status(status),
            f"openai returned HTTP {status}: {exc.message}",
            status_code=status,
            retry_after_s=retry_after,
        )
    return ProviderError(ErrorKind.UNAVAILABLE, f"openai client error: {type(exc).__name__}")


def _usage(raw: Any) -> Usage:
    if raw is None:
        return Usage()
    return Usage(input_tokens=raw.prompt_tokens or 0, output_tokens=raw.completion_tokens or 0)


class OpenAIProvider:
    def __init__(
        self,
        name: str,
        *,
        timeout_s: float,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.name = name
        # An empty key is passed through so construction never fails; the first
        # call then gets a 401, which the gateway treats as UNAVAILABLE and falls back.
        self._client = client or AsyncOpenAI(
            api_key=os.environ.get(api_key_env, ""),
            base_url=base_url,
            timeout=timeout_s,
            max_retries=0,
        )

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        try:
            response: Any = await self._client.chat.completions.create(**build_params(request))
        except openai.OpenAIError as exc:
            raise map_error(exc) from exc
        choice = response.choices[0]
        return ProviderResponse(
            text=choice.message.content or "",
            finish_reason=choice.finish_reason or "stop",
            usage=_usage(response.usage),
            model=response.model,
        )

    async def stream(self, request: ProviderRequest) -> AsyncGenerator[StreamChunk, None]:
        params = build_params(request)
        params["stream"] = True
        params["stream_options"] = {"include_usage": True}
        finish = "stop"
        usage = Usage()
        model = request.model
        try:
            chunks: Any = await self._client.chat.completions.create(**params)
            async for chunk in chunks:
                model = chunk.model or model
                if chunk.usage is not None:
                    usage = _usage(chunk.usage)
                for choice in chunk.choices:
                    if choice.delta.content:
                        yield TextDelta(choice.delta.content)
                    if choice.finish_reason:
                        finish = choice.finish_reason
        except openai.OpenAIError as exc:
            raise map_error(exc) from exc
        yield StreamEnd(finish_reason=finish, usage=usage, model=model)
