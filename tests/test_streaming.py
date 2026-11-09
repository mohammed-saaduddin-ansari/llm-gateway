"""Streaming pass-through: SSE format, fallback before the first token, mid-stream failure."""

from __future__ import annotations

import json
from typing import Any

import httpx

from conftest import Harness


async def stream(h: Harness, team: str = "alpha", **body: Any) -> httpx.Response:
    payload: dict[str, Any] = {
        "model": "chat",
        "stream": True,
        "messages": [{"role": "user", "content": "stream please"}],
    }
    payload.update(body)
    return await h.client.post(
        "/v1/chat/completions", json=payload, headers={"authorization": f"Bearer key-{team}"}
    )


def parse_sse(text: str) -> tuple[list[dict[str, Any]], bool]:
    events, done = [], False
    for block in text.strip().split("\n\n"):
        assert block.startswith("data: ")
        data = block.removeprefix("data: ")
        if data == "[DONE]":
            done = True
        else:
            events.append(json.loads(data))
    return events, done


def content(events: list[dict[str, Any]]) -> str:
    return "".join(e["choices"][0]["delta"].get("content", "") for e in events if e.get("choices"))


async def test_stream_emits_openai_chunks_and_done(harness: Harness) -> None:
    r = await stream(harness, stream_options={"include_usage": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-gateway-provider"] == "primary"
    events, done = parse_sse(r.text)
    assert done
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert content(events) == "Fake reply from pricey. You said: stream please"
    finish = [e["choices"][0]["finish_reason"] for e in events if e.get("choices")]
    assert finish[-1] == "stop"
    assert events[-1]["choices"] == []
    assert events[-1]["usage"]["completion_tokens"] > 0
    assert harness.gateway.budgets.snapshot("alpha").spent_usd > 0


async def test_stream_falls_back_before_first_token(harness: Harness) -> None:
    harness.provider("primary").fail_with = "server_error"
    r = await stream(harness)
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "secondary"
    events, done = parse_sse(r.text)
    assert done
    assert content(events).startswith("Fake reply from cheap.")


async def test_stream_that_cannot_start_gets_a_real_status_code(harness: Harness) -> None:
    harness.provider("primary").fail_with = "server_error"
    harness.provider("secondary").fail_with = "server_error"
    r = await stream(harness)
    assert r.status_code == 502
    assert r.headers["content-type"].startswith("application/json")


async def test_mid_stream_failure_ends_with_error_event_and_charges_partial(
    harness: Harness,
) -> None:
    harness.provider("primary").stream_fail_after = 3
    r = await stream(harness)
    assert r.status_code == 200  # already committed when the failure happened
    events, done = parse_sse(r.text)
    assert not done
    assert events[-1]["error"]["code"] == "stream_interrupted"
    assert content(events) == "Fake reply from"
    assert harness.provider("secondary").calls == 0  # no fallback after the first token
    labels = {"team": "alpha", "route": "chat", "reason": "provider_error"}
    assert harness.metric("llm_gateway_stream_interruptions_total", labels) == 1
    snap = harness.gateway.budgets.snapshot("alpha")
    assert snap.spent_usd > 0
    assert snap.reserved_usd == 0


async def test_streams_bypass_the_cache(harness: Harness) -> None:
    r1 = await stream(harness, temperature=0)
    r2 = await stream(harness, temperature=0)
    assert r1.headers["x-gateway-cache"] == r2.headers["x-gateway-cache"] == "bypass"
    assert harness.provider("primary").calls == 2
