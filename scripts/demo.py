"""Scripted walkthrough of the gateway, fully offline.

Builds the app from config/gateway.fake.yaml and drives it in-process over
HTTP (httpx ASGI transport), so there is no server to start and no key to set.
Every number printed comes from this run.

    make demo
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from llm_gateway.app import create_app
from llm_gateway.config import load_config
from llm_gateway.gateway import Gateway
from llm_gateway.providers import FakeProvider
from llm_gateway.request_log import LOGGER_NAME

ROOT = Path(__file__).resolve().parents[1]


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        event = getattr(record, "event", None)
        if isinstance(event, dict):
            self.events.append(event)


def heading(text: str) -> None:
    print(f"\n== {text} " + "=" * max(0, 66 - len(text)))


def summary(r: httpx.Response) -> str:
    h = r.headers
    if r.status_code != 200:
        return f"{r.status_code} {r.json()['error']['code']}: {r.json()['error']['message']}"
    parts = [
        f"{r.status_code}",
        f"route={h['x-gateway-route']}",
        f"served_by={h['x-gateway-provider']}/{h['x-gateway-model']}",
        f"attempts={h['x-gateway-attempts']}",
        f"cache={h['x-gateway-cache']}",
        f"budget={h['x-gateway-budget']}",
    ]
    if "x-gateway-downgraded-from" in h:
        parts.append(f"downgraded_from={h['x-gateway-downgraded-from']}")
    return " ".join(parts)


async def main() -> None:
    capture = Capture()
    logger = logging.getLogger(LOGGER_NAME)
    logger.addHandler(capture)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    config = load_config(ROOT / "config" / "gateway.fake.yaml")
    gateway = Gateway(config)
    transport = httpx.ASGITransport(app=create_app(gateway))
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:

        async def chat(key: str, **body: Any) -> httpx.Response:
            payload: dict[str, Any] = {
                "model": "chat-standard",
                "messages": [{"role": "user", "content": "Summarise yesterday's incident."}],
            }
            payload.update(body)
            return await client.post(
                "/v1/chat/completions", json=payload, headers={"authorization": f"Bearer {key}"}
            )

        heading("1. A plain request (team search, alias chat-standard)")
        r = await chat("gw-demo-search")
        print(summary(r))
        print("reply:", r.json()["choices"][0]["message"]["content"])
        print("usage:", r.json()["usage"])

        heading("2. Deterministic request twice: second is served from cache")
        for _ in range(2):
            print(summary(await chat("gw-demo-search", temperature=0)))

        heading("3. Primary target down: retry, fall back, then the breaker opens")
        for _ in range(3):
            print(summary(await chat("gw-demo-search", model="chat-flaky")))
        print("circuits:", (await client.get("/readyz")).json()["circuits"])

        heading("4. Streaming pass-through (SSE)")
        r = await chat("gw-demo-search", stream=True)
        chunks = [
            json.loads(line.removeprefix("data: "))
            for line in r.text.split("\n\n")
            if line.startswith("data: {")
        ]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        print(summary(r))
        print(f"{len(chunks)} chunks, then [DONE]: {text!r}")

        heading("5. Outbound redaction (team batch has redact_outbound: true)")
        prompt = "Email jane.doe@example.com, card 4111 1111 1111 1111, key AKIAABCDEFGHIJKLMNOP."
        r = await chat(
            "gw-demo-batch", model="chat-economy", messages=[{"role": "user", "content": prompt}]
        )
        provider = gateway.providers["fake-a"]
        assert isinstance(provider, FakeProvider)
        print(summary(r))
        print("caller sent:      ", prompt)
        print("provider received:", provider.requests[-1].messages[-1].content)

        heading("6. Budgets: team ops (soft $0.003 -> downgrade, hard $0.005)")
        r = await chat("gw-demo-ops")
        print("default max_tokens (512):", summary(r))
        downgraded = 0
        for i in range(100):
            r = await chat(
                "gw-demo-ops",
                max_tokens=64,
                messages=[{"role": "user", "content": f"Status check number {i}."}],
            )
            line = summary(r)
            if "downgraded" in line:
                downgraded += 1
            if i < 2 or (downgraded == 1 and "downgraded" in line) or r.status_code != 200:
                print(f"#{i:02d} max_tokens=64: {line}")
            if r.status_code == 429:
                print(
                    f"({downgraded} requests were served on the cheaper route before the hard stop)"
                )
                print("retry-after:", r.headers["retry-after"], "seconds (until the period resets)")
                break
        usage = (
            await client.get("/v1/usage", headers={"authorization": "Bearer gw-demo-ops"})
        ).json()
        print(
            f"ops spent ${usage['spent_usd']:.6f} of ${usage['hard_usd']} hard limit, "
            f"reserved ${usage['reserved_usd']}"
        )

        heading("7. Tool or function calling is refused, not silently dropped")
        print(summary(await chat("gw-demo-search", tools=[{"type": "function"}])))

        heading("8. One structured log line (prompt preview is redacted)")
        batch_event = next(e for e in capture.events if e["team"] == "batch")
        print(json.dumps(batch_event, indent=2))

        heading("9. A few Prometheus series")
        metrics = (await client.get("/metrics")).text
        wanted = (
            "llm_gateway_fallbacks_total{",
            "llm_gateway_circuit_rejections_total{",
            "llm_gateway_budget_rejections_total{",
            "llm_gateway_budget_downgrades_total{",
            'llm_gateway_requests_total{cache="hit"',
            'llm_gateway_redactions_total{rule="email",where="outbound"}',
        )
        for line in metrics.splitlines():
            if line.startswith(wanted):
                print(line)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
