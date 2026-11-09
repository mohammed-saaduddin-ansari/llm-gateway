from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from llm_gateway.app import create_app
from llm_gateway.config import GatewayConfig, hash_key, parse_config
from llm_gateway.gateway import Gateway
from llm_gateway.providers import FakeProvider, Provider
from llm_gateway.telemetry import setup_tracing

SPANS = InMemorySpanExporter()
setup_tracing(SPANS)

KEYS = {"alpha": "key-alpha", "beta": "key-beta", "tight": "key-tight"}

# Prices are chosen so costs are easy to reason about: 1 USD per 1M tokens in and out
# on "cheap", 10/10 on "pricey".
CONFIG = f"""
providers:
  primary: {{type: fake, timeout_s: 5}}
  secondary: {{type: fake, timeout_s: 5}}
pricing:
  primary:
    pricey: {{input_per_mtok: 10, output_per_mtok: 10}}
    cheap: {{input_per_mtok: 1, output_per_mtok: 1}}
  secondary:
    cheap: {{input_per_mtok: 1, output_per_mtok: 1}}
routes:
  - alias: chat
    tier: standard
    targets:
      - {{provider: primary, model: pricey}}
      - {{provider: secondary, model: cheap}}
    max_tokens_default: 100
    max_tokens_limit: 1000
    downgrade_to: chat-cheap
  - alias: chat-cheap
    tier: economy
    targets:
      - {{provider: secondary, model: cheap}}
    max_tokens_default: 100
  - alias: chat-premium
    tier: premium
    targets:
      - {{provider: primary, model: pricey}}
teams:
  - name: alpha
    api_key_sha256: ["{hash_key(KEYS["alpha"])}"]
    allowed_tiers: [economy, standard]
  - name: beta
    api_key_sha256: ["{hash_key(KEYS["beta"])}"]
    allowed_tiers: [economy, standard]
    redact_outbound: true
  - name: tight
    api_key_sha256: ["{hash_key(KEYS["tight"])}"]
    allowed_tiers: [economy, standard]
    budget: {{period: monthly, soft_usd: 0.002, hard_usd: 0.004, on_soft_limit: downgrade}}
resilience:
  max_attempts_per_target: 2
  backoff_base_s: 0.01
  backoff_cap_s: 0.05
  breaker: {{failure_threshold: 3, reset_timeout_s: 30}}
cache: {{enabled: true, ttl_s: 60, max_entries: 100, scope: team}}
logging: {{bodies: redacted, body_max_chars: 200}}
"""


class FakeClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class Harness:
    def __init__(self, gateway: Gateway, client: httpx.AsyncClient) -> None:
        self.gateway = gateway
        self.client = client
        self.sleeps: list[float] = []

    def provider(self, name: str) -> FakeProvider:
        p = self.gateway.providers[name]
        assert isinstance(p, FakeProvider)
        return p

    async def chat(
        self, team: str = "alpha", *, headers: dict[str, str] | None = None, **body: Any
    ) -> httpx.Response:
        payload: dict[str, Any] = {
            "model": "chat",
            "messages": [{"role": "user", "content": "hello there"}],
        }
        payload.update(body)
        return await self.client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"authorization": f"Bearer {KEYS[team]}", **(headers or {})},
        )

    def metric(self, name: str, labels: dict[str, str]) -> float:
        value = self.gateway.metrics.registry.get_sample_value(name, labels)
        return 0.0 if value is None else value


MakeHarness = Callable[..., Any]


@pytest.fixture
async def make_harness() -> AsyncIterator[MakeHarness]:
    clients: list[httpx.AsyncClient] = []

    def make(
        config: GatewayConfig | None = None,
        providers: dict[str, Provider] | None = None,
        monotonic: FakeClock | None = None,
    ) -> Harness:
        cfg = config or parse_config(CONFIG, env={})
        provs = providers or {name: FakeProvider(name) for name in cfg.providers}
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        kwargs: dict[str, Any] = {"sleep": fake_sleep}
        if monotonic is not None:
            kwargs["monotonic"] = monotonic
        gateway = Gateway(cfg, provs, **kwargs)
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(gateway)), base_url="http://gateway"
        )
        clients.append(client)
        harness = Harness(gateway, client)
        harness.sleeps = sleeps
        return harness

    yield make
    for client in clients:
        await client.aclose()


@pytest.fixture
def harness(make_harness: MakeHarness) -> Harness:
    h: Harness = make_harness()
    return h


@pytest.fixture
def spans() -> InMemorySpanExporter:
    SPANS.clear()
    return SPANS
