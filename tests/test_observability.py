"""Metrics exposition and trace spans."""

from __future__ import annotations

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from conftest import Harness


async def test_metrics_endpoint_exposes_tokens_cost_latency_errors(harness: Harness) -> None:
    harness.provider("primary").script.append("server_error")
    await harness.chat()
    text = (await harness.client.get("/metrics")).text
    for name in (
        'llm_gateway_requests_total{cache="bypass",route="chat",status="200",team="alpha"} 1.0',
        'llm_gateway_tokens_total{direction="output",model="pricey",provider="primary",team="alpha"}',
        'llm_gateway_cost_usd_total{model="pricey",provider="primary",team="alpha"}',
        'llm_gateway_provider_errors_total{kind="transient",model="pricey",provider="primary"} 1.0',
        "llm_gateway_request_duration_seconds_bucket",
        'llm_gateway_circuit_state{model="pricey",provider="primary"} 0.0',
        'llm_gateway_budget_limit_usd{kind="hard",team="tight"} 0.004',
    ):
        assert name in text, name


async def test_unauthenticated_requests_are_counted_without_a_team(harness: Harness) -> None:
    await harness.client.post("/v1/chat/completions", json={})
    labels = {"team": "_unauthenticated", "route": "", "status": "401", "cache": "bypass"}
    assert harness.metric("llm_gateway_requests_total", labels) == 1


async def test_spans_carry_metadata_but_no_prompt_text(
    harness: Harness, spans: InMemorySpanExporter
) -> None:
    harness.provider("primary").fail_with = "server_error"
    await harness.chat(messages=[{"role": "user", "content": "top secret plans"}])
    finished = spans.get_finished_spans()
    names = [s.name for s in finished]
    assert names.count("gateway.attempt") == 3
    assert names.count("gateway.request") == 1
    request = next(s for s in finished if s.name == "gateway.request")
    attrs = dict(request.attributes or {})
    assert attrs["gateway.team"] == "alpha"
    assert attrs["gen_ai.response.model"] == "cheap"
    assert attrs["gen_ai.usage.output_tokens"] > 0
    attempts = [s for s in finished if s.name == "gateway.attempt"]
    assert all(
        s.parent is not None and s.parent.span_id == request.context.span_id for s in attempts
    )
    for span in finished:
        assert "top secret" not in str(dict(span.attributes or {}))


async def test_health_endpoints(harness: Harness) -> None:
    assert (await harness.client.get("/healthz")).json() == {"status": "ok"}
    ready = (await harness.client.get("/readyz")).json()
    assert ready["circuits"] == {
        "primary/pricey": "closed",
        "secondary/cheap": "closed",
    }
