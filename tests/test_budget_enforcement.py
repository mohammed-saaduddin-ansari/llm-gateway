"""Budget enforcement end to end: soft warning, downgrade, hard stop, reservations."""

from __future__ import annotations

import asyncio

from conftest import CONFIG, Harness, MakeHarness
from llm_gateway.config import parse_config
from llm_gateway.providers import FakeProvider

HARD = 0.004


async def test_soft_limit_downgrades_then_hard_limit_stops(harness: Harness) -> None:
    states: list[str] = []
    downgraded = False
    rejected = None
    for i in range(200):
        r = await harness.chat("tight", messages=[{"role": "user", "content": f"request {i}"}])
        if r.status_code == 429:
            rejected = r
            break
        assert r.status_code == 200
        states.append(r.headers["x-gateway-budget"])
        if r.headers.get("x-gateway-downgraded-from") == "chat":
            downgraded = True
            assert r.headers["x-gateway-route"] == "chat-cheap"
            assert r.headers["x-gateway-model"] == "cheap"

    assert "soft" in states
    assert downgraded
    assert rejected is not None
    assert rejected.json()["error"]["code"] == "budget_exceeded"
    assert int(rejected.headers["retry-after"]) > 0
    snap = harness.gateway.budgets.snapshot("tight")
    assert snap.spent_usd <= HARD  # never overshoots
    assert snap.reserved_usd == 0
    assert harness.metric("llm_gateway_budget_rejections_total", {"team": "tight"}) >= 1
    assert harness.metric("llm_gateway_budget_spend_usd", {"team": "tight"}) == snap.spent_usd


async def test_worst_case_reservation_refuses_request_that_could_overshoot(
    make_harness: MakeHarness,
) -> None:
    text = CONFIG.replace(", on_soft_limit: downgrade", "")  # this team only warns
    h: Harness = make_harness(config=parse_config(text, env={}))
    # Nothing spent yet, but 1000 output tokens at the priciest target could cost
    # more than the whole hard limit.
    r = await h.chat("tight", max_tokens=1000)
    assert r.status_code == 429
    assert "lower max_tokens" in r.json()["error"]["message"]
    assert h.provider("primary").calls == 0
    # The same request with a smaller ceiling fits.
    assert (await h.chat("tight", max_tokens=50)).status_code == 200


async def test_downgrade_team_is_moved_to_a_cheaper_route_when_worst_case_does_not_fit(
    harness: Harness,
) -> None:
    r = await harness.chat("tight", max_tokens=1000)
    assert r.status_code == 200
    assert r.headers["x-gateway-downgraded-from"] == "chat"
    assert r.headers["x-gateway-route"] == "chat-cheap"
    labels = {"team": "tight", "from_route": "chat", "to_route": "chat-cheap"}
    assert harness.metric("llm_gateway_budget_downgrades_total", labels) == 1


async def test_concurrent_requests_cannot_overshoot_hard_limit(make_harness: MakeHarness) -> None:
    # Worst case per request (7 prompt + 100 output tokens at $10/M) is ~$0.00107,
    # so exactly two fit under $0.0025 while they are in flight together.
    text = CONFIG.replace(
        "soft_usd: 0.002, hard_usd: 0.004, on_soft_limit: downgrade", "hard_usd: 0.0025"
    )
    h: Harness = make_harness(
        config=parse_config(text, env={}),
        providers={
            "primary": FakeProvider("primary", latency_ms=50),
            "secondary": FakeProvider("secondary"),
        },
    )
    results = await asyncio.gather(*(h.chat("tight") for _ in range(6)))
    codes = sorted(r.status_code for r in results)
    assert codes == [200, 200, 429, 429, 429, 429]
    snap = h.gateway.budgets.snapshot("tight")
    assert snap.reserved_usd == 0
    assert snap.spent_usd < 0.0025
    # Once the in-flight reservations settle at actual cost, there is room again.
    assert (await h.chat("tight")).status_code == 200


async def test_usage_endpoint_reports_period_and_limits(harness: Harness) -> None:
    await harness.chat("tight")
    r = await harness.client.get("/v1/usage", headers={"authorization": "Bearer key-tight"})
    body = r.json()
    assert body["team"] == "tight"
    assert body["hard_usd"] == HARD
    assert body["spent_usd"] > 0
    assert body["state"] == "ok"
