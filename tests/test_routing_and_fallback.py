"""Routing, auth, retries, fallback, circuit breaking and timeouts, through HTTP."""

from __future__ import annotations

from conftest import CONFIG, FakeClock, Harness, MakeHarness
from llm_gateway.config import parse_config
from llm_gateway.providers import FakeProvider


async def test_happy_path_returns_openai_shape_and_gateway_headers(harness: Harness) -> None:
    r = await harness.chat()
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert (
        body["choices"][0]["message"]["content"] == "Fake reply from pricey. You said: hello there"
    )
    assert body["choices"][0]["finish_reason"] == "stop"
    assert (
        body["usage"]["total_tokens"]
        == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )
    assert r.headers["x-gateway-route"] == "chat"
    assert r.headers["x-gateway-provider"] == "primary"
    assert r.headers["x-gateway-attempts"] == "1"
    assert r.headers["x-request-id"].startswith("gw-")


async def test_missing_and_wrong_keys_are_401(harness: Harness) -> None:
    r = await harness.client.post("/v1/chat/completions", json={"model": "chat", "messages": []})
    assert r.status_code == 401
    r = await harness.client.post(
        "/v1/chat/completions",
        json={"model": "chat", "messages": [{"role": "user", "content": "x"}]},
        headers={"authorization": "Bearer nope"},
    )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


async def test_unknown_alias_404_and_disallowed_tier_403(harness: Harness) -> None:
    assert (await harness.chat(model="gpt-whatever")).status_code == 404
    r = await harness.chat(model="chat-premium")
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "tier_not_allowed"


async def test_tier_alias_routes_to_first_route_of_that_tier(harness: Harness) -> None:
    r = await harness.chat(model="tier:economy")
    assert r.status_code == 200
    assert r.headers["x-gateway-route"] == "chat-cheap"


async def test_unsupported_fields_rejected_unknown_fields_reported(harness: Harness) -> None:
    r = await harness.chat(tools=[{"type": "function"}])
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_parameter"
    r = await harness.chat(seed=7)
    assert r.status_code == 200
    assert r.headers["x-gateway-ignored-params"] == "seed"


async def test_max_tokens_over_route_limit_is_400(harness: Harness) -> None:
    r = await harness.chat(max_tokens=5000)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "max_tokens_too_large"


async def test_validation_errors_use_openai_error_shape(harness: Harness) -> None:
    r = await harness.chat(messages=[{"role": "tool", "content": "x"}])
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_request"


async def test_transient_error_retried_on_same_target(harness: Harness) -> None:
    harness.provider("primary").script.extend(["server_error", None])
    r = await harness.chat()
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "primary"
    assert r.headers["x-gateway-attempts"] == "2"
    assert len(harness.sleeps) == 1
    assert 0 <= harness.sleeps[0] <= 0.05
    assert (
        harness.metric("llm_gateway_retries_total", {"provider": "primary", "model": "pricey"}) == 1
    )


async def test_fallback_after_retries_exhausted(harness: Harness) -> None:
    harness.provider("primary").fail_with = "server_error"
    r = await harness.chat()
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "secondary"
    assert r.headers["x-gateway-model"] == "cheap"
    assert r.headers["x-gateway-attempts"] == "3"
    assert harness.provider("primary").calls == 2
    labels = {"route": "chat", "from_target": "primary/pricey", "to_target": "secondary/cheap"}
    assert harness.metric("llm_gateway_fallbacks_total", labels) == 1
    # Cost is charged at the price of the model that actually served the request.
    snap = (
        await harness.client.get("/v1/usage", headers={"authorization": "Bearer key-alpha"})
    ).json()
    usage = r.json()["usage"]
    assert snap["spent_usd"] == round(usage["total_tokens"] * 1 / 1_000_000, 6)


async def test_unavailable_target_falls_back_without_retry(harness: Harness) -> None:
    harness.provider("primary").script.append("auth")
    r = await harness.chat()
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "secondary"
    assert r.headers["x-gateway-attempts"] == "2"
    assert harness.provider("primary").calls == 1
    assert harness.sleeps == []


async def test_client_error_is_returned_without_fallback(harness: Harness) -> None:
    harness.provider("primary").script.append("bad_request")
    r = await harness.chat()
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "upstream_rejected_request"
    assert harness.provider("secondary").calls == 0


async def test_all_targets_failing_is_502_and_releases_reservation(harness: Harness) -> None:
    harness.provider("primary").fail_with = "server_error"
    harness.provider("secondary").fail_with = "rate_limit"
    r = await harness.chat()
    assert r.status_code == 502
    err = r.json()["error"]
    assert err["code"] == "upstream_unavailable"
    assert "primary/pricey" in err["message"]
    assert "secondary/cheap" in err["message"]
    snap = harness.gateway.budgets.snapshot("alpha")
    assert snap.reserved_usd == 0
    assert snap.spent_usd == 0


async def test_circuit_opens_skips_target_then_recovers(make_harness: MakeHarness) -> None:
    clock = FakeClock()
    h: Harness = make_harness(monotonic=clock)
    primary = h.provider("primary")
    primary.fail_with = "server_error"
    state = {"provider": "primary", "model": "pricey"}

    await h.chat()  # two failures on primary, then fallback
    await h.chat()  # third consecutive failure opens the breaker
    assert h.metric("llm_gateway_circuit_state", state) == 2
    assert primary.calls == 3

    r = await h.chat()  # primary skipped entirely
    assert r.headers["x-gateway-provider"] == "secondary"
    assert primary.calls == 3
    assert h.metric("llm_gateway_circuit_rejections_total", state) == 1
    assert (await h.client.get("/readyz")).json()["circuits"]["primary/pricey"] == "open"

    clock.t += 30  # reset timeout passes; the next request is the half-open probe
    primary.fail_with = None
    r = await h.chat()
    assert r.headers["x-gateway-provider"] == "primary"
    assert h.metric("llm_gateway_circuit_state", state) == 0


async def test_slow_target_times_out_and_falls_back(make_harness: MakeHarness) -> None:
    cfg = parse_config(
        CONFIG.replace(
            "primary: {type: fake, timeout_s: 5}", "primary: {type: fake, timeout_s: 0.05}"
        ),
        env={},
    )
    h: Harness = make_harness(
        config=cfg,
        providers={
            "primary": FakeProvider("primary", latency_ms=500),
            "secondary": FakeProvider("secondary"),
        },
    )
    r = await h.chat()
    assert r.status_code == 200
    assert r.headers["x-gateway-provider"] == "secondary"
    assert (
        h.metric(
            "llm_gateway_provider_errors_total",
            {"provider": "primary", "model": "pricey", "kind": "transient"},
        )
        == 2
    )


async def test_route_deadline_bounds_retries_and_fallback(make_harness: MakeHarness) -> None:
    text = CONFIG.replace(
        "primary: {type: fake, timeout_s: 5}", "primary: {type: fake, timeout_s: 0.05}"
    )
    text = text.replace(
        "    max_tokens_limit: 1000\n", "    max_tokens_limit: 1000\n    deadline_s: 0.08\n"
    )
    h: Harness = make_harness(
        config=parse_config(text, env={}),
        providers={
            "primary": FakeProvider("primary", latency_ms=500),
            "secondary": FakeProvider("secondary"),
        },
    )
    r = await h.chat()
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "deadline_exceeded"
    assert h.provider("secondary").calls == 0


async def test_models_lists_only_allowed_routes(harness: Harness) -> None:
    r = await harness.client.get("/v1/models", headers={"authorization": "Bearer key-alpha"})
    assert {m["id"] for m in r.json()["data"]} == {"chat", "chat-cheap"}
