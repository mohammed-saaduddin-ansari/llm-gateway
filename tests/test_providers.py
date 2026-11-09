from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import httpx2
import openai
import pytest

from llm_gateway.providers import ErrorKind, Message, ProviderError, ProviderRequest, StreamEnd
from llm_gateway.providers import anthropic_provider as ap
from llm_gateway.providers import openai_provider as op
from llm_gateway.providers.fake import FakeProvider


def req(model: str = "m", **kw: Any) -> ProviderRequest:
    messages = kw.pop(
        "messages",
        (
            Message("system", "be brief"),
            Message("user", "hello"),
            Message("user", "again"),
        ),
    )
    return ProviderRequest(
        model=model, messages=messages, max_tokens=kw.pop("max_tokens", 100), **kw
    )


# --- fake ------------------------------------------------------------------


async def test_fake_is_deterministic() -> None:
    p = FakeProvider()
    a = await p.complete(req())
    b = await p.complete(req())
    assert a == b
    assert a.text == "Fake reply from m. You said: again"
    assert a.usage.output_tokens > 0


async def test_fake_fail_first_then_recover() -> None:
    p = FakeProvider(fail_with="rate_limit", fail_first=2)
    for _ in range(2):
        with pytest.raises(ProviderError) as info:
            await p.complete(req())
        assert info.value.kind is ErrorKind.TRANSIENT
    assert (await p.complete(req())).finish_reason == "stop"


async def test_fake_truncates_to_max_tokens() -> None:
    r = await FakeProvider().complete(req(max_tokens=3))
    assert r.finish_reason == "length"
    assert len(r.text) == 12


async def test_fake_stream_ends_with_usage() -> None:
    chunks = [c async for c in FakeProvider().stream(req())]
    assert isinstance(chunks[-1], StreamEnd)
    text = "".join(c.text for c in chunks[:-1] if not isinstance(c, StreamEnd))
    assert text == "Fake reply from m. You said: again"


# --- anthropic ---------------------------------------------------------------


def test_anthropic_params_hoist_system_merge_turns_and_drop_sampling() -> None:
    params, dropped = ap.build_params(req(temperature=0.0, top_p=0.9, stop=("END",), effort="low"))
    assert params["system"] == "be brief"
    assert params["messages"] == [{"role": "user", "content": "hello\n\nagain"}]
    assert params["stop_sequences"] == ["END"]
    assert params["output_config"] == {"effort": "low"}
    assert "temperature" not in params
    assert "top_p" not in params
    assert dropped == ("temperature", "top_p")


class _Recorder:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


def _anthropic_message(model: str, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="hi"),
        ],
        stop_reason=stop_reason,
        model=model,
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=2,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=4,
        ),
    )


async def test_anthropic_sends_refusal_fallback_only_for_supported_models() -> None:
    stable, beta = (
        _Recorder(_anthropic_message("claude-haiku-5-5")),
        _Recorder(_anthropic_message("claude-opus-5-5", "refusal")),
    )
    client: Any = SimpleNamespace(messages=stable, beta=SimpleNamespace(messages=beta))
    provider = ap.AnthropicProvider("anthropic", timeout_s=5, client=client)

    r1 = await provider.complete(req("claude-haiku-5-5"))
    assert r1.text == "hi"
    assert r1.usage.cache_write_tokens == 4
    assert stable.calls
    assert "fallbacks" not in stable.calls[0]

    r2 = await provider.complete(req("claude-opus-5-5"))
    assert beta.calls[0]["fallbacks"] == "default"
    assert beta.calls[0]["betas"] == [ap.FALLBACK_BETA]
    assert r2.finish_reason == "content_filter"


def _anthropic_status_error(
    cls: type[anthropic.APIStatusError], status: int, **headers: str
) -> Exception:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(
        "boom", response=httpx2.Response(status, headers=headers, request=request), body=None
    )


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (
            _anthropic_status_error(anthropic.RateLimitError, 429, **{"retry-after": "2"}),
            ErrorKind.TRANSIENT,
        ),
        (_anthropic_status_error(anthropic.InternalServerError, 529), ErrorKind.TRANSIENT),
        (_anthropic_status_error(anthropic.AuthenticationError, 401), ErrorKind.UNAVAILABLE),
        (_anthropic_status_error(anthropic.NotFoundError, 404), ErrorKind.UNAVAILABLE),
        (_anthropic_status_error(anthropic.BadRequestError, 400), ErrorKind.CLIENT),
        (
            anthropic.APITimeoutError(request=httpx2.Request("POST", "https://api.anthropic.com")),
            ErrorKind.TRANSIENT,
        ),
    ],
)
def test_anthropic_error_classification(exc: Exception, kind: ErrorKind) -> None:
    assert ap.map_error(exc).kind is kind


def test_anthropic_retry_after_parsed() -> None:
    err = ap.map_error(
        _anthropic_status_error(anthropic.RateLimitError, 429, **{"retry-after": "2"})
    )
    assert err.retry_after_s == 2.0
    assert err.status_code == 429


# --- openai ------------------------------------------------------------------


def test_openai_params_pass_sampling_through() -> None:
    params = op.build_params(req(temperature=0.0, stop=("X",)))
    assert params["temperature"] == 0.0
    assert params["max_completion_tokens"] == 100
    assert params["messages"][0] == {"role": "system", "content": "be brief"}


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (429, ErrorKind.TRANSIENT),
        (503, ErrorKind.TRANSIENT),
        (401, ErrorKind.UNAVAILABLE),
        (400, ErrorKind.CLIENT),
    ],
)
def test_openai_error_classification(status: int, kind: ErrorKind) -> None:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    exc = openai.APIStatusError("boom", response=httpx.Response(status, request=request), body=None)
    assert op.map_error(exc).kind is kind
