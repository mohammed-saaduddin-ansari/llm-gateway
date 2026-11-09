"""Prometheus metrics.

Label values come only from configuration (team names, route aliases,
provider and model names) or small fixed sets (status, error kind), so
cardinality is bounded by the config file. Never label by API key, user id,
request id or prompt.

Each Gateway gets its own registry, so tests can build many apps in one process.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120)


class GatewayMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "llm_gateway_requests",
            "Requests handled, by outcome.",
            ["team", "route", "status", "cache"],
            registry=r,
        )
        self.request_latency = Histogram(
            "llm_gateway_request_duration_seconds",
            "End-to-end request latency as seen by the caller (time to last byte).",
            ["team", "route", "stream"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.provider_latency = Histogram(
            "llm_gateway_provider_duration_seconds",
            "Latency of individual provider attempts.",
            ["provider", "model", "outcome"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.ttft = Histogram(
            "llm_gateway_time_to_first_token_seconds",
            "Streaming: time from request start to the first token sent.",
            ["team", "route"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.tokens = Counter(
            "llm_gateway_tokens",
            "Tokens reported by providers.",
            ["team", "provider", "model", "direction"],
            registry=r,
        )
        self.cost = Counter(
            "llm_gateway_cost_usd",
            "Spend in USD, computed from the configured price table.",
            ["team", "provider", "model"],
            registry=r,
        )
        self.provider_errors = Counter(
            "llm_gateway_provider_errors",
            "Failed provider attempts by error kind.",
            ["provider", "model", "kind"],
            registry=r,
        )
        self.retries = Counter(
            "llm_gateway_retries", "Retries on the same target.", ["provider", "model"], registry=r
        )
        self.fallbacks = Counter(
            "llm_gateway_fallbacks",
            "Moves from one target to the next within a route.",
            ["route", "from_target", "to_target"],
            registry=r,
        )
        self.breaker_state = Gauge(
            "llm_gateway_circuit_state",
            "Circuit breaker state per target: 0 closed, 1 half-open, 2 open.",
            ["provider", "model"],
            registry=r,
        )
        self.breaker_rejections = Counter(
            "llm_gateway_circuit_rejections",
            "Targets skipped because their breaker was open.",
            ["provider", "model"],
            registry=r,
        )
        self.budget_spend = Gauge(
            "llm_gateway_budget_spend_usd",
            "Spend in the current budget period.",
            ["team"],
            registry=r,
        )
        self.budget_limit = Gauge(
            "llm_gateway_budget_limit_usd",
            "Configured budget limits.",
            ["team", "kind"],
            registry=r,
        )
        self.budget_rejections = Counter(
            "llm_gateway_budget_rejections",
            "Requests refused by a hard budget limit.",
            ["team"],
            registry=r,
        )
        self.downgrades = Counter(
            "llm_gateway_budget_downgrades",
            "Requests moved to a cheaper route after a soft limit.",
            ["team", "from_route", "to_route"],
            registry=r,
        )
        self.redactions = Counter(
            "llm_gateway_redactions",
            "Redaction matches by rule and where they were applied.",
            ["rule", "where"],
            registry=r,
        )
        self.stream_interruptions = Counter(
            "llm_gateway_stream_interruptions",
            "Streams that ended early: provider error after the first token, or client disconnect.",
            ["team", "route", "reason"],
            registry=r,
        )
