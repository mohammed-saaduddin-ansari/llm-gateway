"""Response cache policy and redaction, through HTTP."""

from __future__ import annotations

import json
import logging

import pytest

from conftest import Harness


async def test_temperature_zero_requests_are_cached_and_free(harness: Harness) -> None:
    first = await harness.chat(temperature=0)
    assert first.headers["x-gateway-cache"] == "miss"
    spent = harness.gateway.budgets.snapshot("alpha").spent_usd
    second = await harness.chat(temperature=0)
    assert second.headers["x-gateway-cache"] == "hit"
    assert second.json()["choices"] == first.json()["choices"]
    assert harness.provider("primary").calls == 1
    assert harness.gateway.budgets.snapshot("alpha").spent_usd == spent


async def test_non_deterministic_requests_bypass_cache(harness: Harness) -> None:
    for _ in range(2):
        r = await harness.chat()
        assert r.headers["x-gateway-cache"] == "bypass"
    assert harness.provider("primary").calls == 2


async def test_cache_opt_in_and_opt_out_headers(harness: Harness) -> None:
    await harness.chat(headers={"x-gateway-cache": "allow"})
    r = await harness.chat(headers={"x-gateway-cache": "allow"})
    assert r.headers["x-gateway-cache"] == "hit"
    r = await harness.chat(temperature=0, headers={"x-gateway-cache": "bypass"})
    assert r.headers["x-gateway-cache"] == "bypass"


async def test_cache_is_scoped_per_team(harness: Harness) -> None:
    await harness.chat("alpha", temperature=0)
    r = await harness.chat("tight", temperature=0)
    assert r.headers["x-gateway-cache"] == "miss"


async def test_truncated_responses_are_not_cached(harness: Harness) -> None:
    await harness.chat(temperature=0, max_tokens=2)
    r = await harness.chat(temperature=0, max_tokens=2)
    assert r.json()["choices"][0]["finish_reason"] == "length"
    assert r.headers["x-gateway-cache"] == "miss"


SECRETY = "my email is jane@example.com and my key is sk-ant-api03-" + "x" * 30


async def test_logs_are_redacted_and_never_contain_the_api_key(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="llm_gateway.requests")
    await harness.chat(messages=[{"role": "user", "content": SECRETY}])
    events = [r.event for r in caplog.records if hasattr(r, "event")]  # type: ignore[attr-defined]
    assert len(events) == 1
    dumped = json.dumps(events[0])
    assert "jane@example.com" not in dumped
    assert "sk-ant-api03" not in dumped
    assert "key-alpha" not in dumped
    assert "[REDACTED:email]" in events[0]["prompt_preview"]
    assert "[REDACTED:anthropic_key]" in events[0]["response_preview"]
    assert harness.metric("llm_gateway_redactions_total", {"rule": "email", "where": "log"}) == 1


async def test_outbound_redaction_only_for_teams_that_ask(harness: Harness) -> None:
    await harness.chat("alpha", messages=[{"role": "user", "content": SECRETY}])
    sent_raw = harness.provider("primary").requests[-1].messages[-1].content
    assert "jane@example.com" in sent_raw

    await harness.chat("beta", messages=[{"role": "user", "content": SECRETY}])
    sent = harness.provider("primary").requests[-1].messages[-1].content
    assert "jane@example.com" not in sent
    assert "[REDACTED:email]" in sent
    assert (
        harness.metric("llm_gateway_redactions_total", {"rule": "email", "where": "outbound"}) == 1
    )


async def test_provider_error_messages_are_redacted_before_returning(harness: Harness) -> None:
    from llm_gateway.providers import ErrorKind, ProviderError

    class Leaky:
        name = "primary"
        calls = 0

        async def complete(self, request: object) -> object:
            raise ProviderError(
                ErrorKind.CLIENT, "bad input near 'jane@example.com'", status_code=400
            )

    harness.gateway.providers["primary"] = Leaky()  # type: ignore[assignment]
    r = await harness.chat()
    assert r.status_code == 400
    assert "jane@example.com" not in r.text
