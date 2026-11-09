# Reference

Details that are useful when running or changing the gateway but too long for
the README.

## API surface

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completions, text only, streaming or not (OpenAI request and response shape) |
| `GET /v1/models` | Route aliases the caller's team may use |
| `GET /v1/usage` | The caller's spend, reservations and limits for the current period |
| `GET /healthz`, `GET /readyz` | Liveness; readiness plus each target's breaker state |
| `GET /metrics` | Prometheus exposition (unauthenticated: keep it on an internal network) |

Response headers: `x-request-id`, `x-gateway-route`, `x-gateway-provider`,
`x-gateway-model`, `x-gateway-attempts`, `x-gateway-cache`
(`hit`/`miss`/`bypass`), `x-gateway-budget` (`ok`/`soft`/`hard`),
`x-gateway-downgraded-from`, `x-gateway-ignored-params`.

## Request lifecycle

A request to `POST /v1/chat/completions` goes through these steps, in
`src/llm_gateway/gateway.py`:

1. **Authenticate.** The bearer key is hashed with SHA-256 and looked up.
   Config only holds digests. Keys are random 256-bit tokens, not passwords,
   so a fast hash is enough. The key is checked before the body is parsed, so
   an unauthenticated caller learns nothing about the schema.
2. **Prepare.** `model` is either a route alias (`chat-standard`) or a tier
   (`tier:economy`, which means the first route of that tier). The route's
   tier must be in the team's `allowed_tiers`. Fields that would change the
   meaning of the answer if dropped (`tools`, `response_format`, `n > 1` and
   so on) get a 400. Unknown harmless fields are ignored and named in
   `x-gateway-ignored-params`.
3. **Soft limit.** A team with `on_soft_limit: downgrade` is moved to the
   route's `downgrade_to` in two cases: it is past its soft limit, or the
   requested route's worst case would no longer fit under the hard limit.
   Otherwise it gets `x-gateway-budget: soft` as a warning.
4. **Hard limit and cache.** A team at its hard limit is refused, cache hits
   included, so what callers see does not depend on what happens to be cached.
   A deterministic request is then looked up in the cache.
5. **Reserve.** The worst case (estimated prompt tokens plus `max_tokens`,
   priced at the most expensive target the route can fall back to) is
   reserved against the hard limit. If it does not fit, the caller gets a 429
   that says how much is left.
6. **Target chain.** Targets are tried in route order. A target whose breaker
   is open is skipped. Each attempt gets `min(provider timeout, time left
   before the route deadline)`. Errors are sorted into three kinds:
   - *transient* (429, 5xx, timeouts, connection errors): retry the same
     target with full-jitter backoff, honouring `Retry-After` when it fits
     under the cap, then fall back;
   - *unavailable* (401, 403, 404): no retry, fall back at once;
   - *client* (400, 413, 422): returned to the caller straight away, since
     every target would reject the request.
7. **Settle.** The reservation is swapped for the real cost, worked out from
   the provider's reported usage and the price of the model that actually
   served the request.
8. **Record.** Prometheus counters and histograms, one JSON log line, and span
   attributes.

## Configuration

There is one YAML file (`config/gateway.fake.yaml` for offline use,
`config/gateway.example.yaml` for Claude). `${VAR}` and `${VAR:-default}` are
expanded from the environment, so model ids and key digests can change per
environment. Start-up validation is strict: an unknown provider, a duplicate
key digest, or a routable model without a price is an error, because a budget
cannot be enforced on a model whose cost is unknown.
`uv run llm-gateway check-config <path>` validates a file and prints the route
chains.

The cost table is configuration. The example file lists Anthropic's published
prices as of 2026-10-06, with a note to check them before trusting the budget
numbers. The fake models have made-up prices. Tiered and long-context pricing
are not modelled.

## Redaction

| Place | Redacted? | Why |
|---|---|---|
| Logs (prompt and response previews, provider error text) | Always, then truncated | Logs are kept for a long time and widely readable. Redaction runs before truncation so a cut can never leave half a secret. Provider errors are included because they sometimes echo input back. |
| Outbound prompt to the provider | Only for teams with `redact_outbound: true` | Redacting a prompt changes its meaning, so it is opt-in per team. The cache key is computed after redaction, so it stays consistent. |
| Responses to the caller | Never | It is the caller's own data. |
| Spans and metrics | Not needed | They never carry prompt or response text, only metadata. |

The rules are regular expressions run in order (`src/llm_gateway/redaction.py`):
private keys, Anthropic/OpenAI/AWS/GitHub/Slack credentials, JWTs, bearer
tokens, `password=`-style assignments, email addresses, card numbers (with a
Luhn check so order numbers are left alone), `+`-prefixed phone numbers and
IPv4 addresses.

## Observability

- **Metrics** (`/metrics`, all prefixed `llm_gateway_`): requests by
  team/route/status/cache, end-to-end latency, provider attempt latency, time
  to first token, tokens by direction, cost in USD, provider errors by kind,
  retries, fallbacks, breaker state and skips, budget spend, limits,
  rejections and downgrades, redaction matches, stream interruptions.
- **Dashboard**: `deploy/grafana/dashboards/llm-gateway.json` (19 panels,
  filterable by team), provisioned automatically by docker compose.
- **Traces**: one `gateway.request` span per request with a child
  `gateway.attempt` span per provider attempt. Attributes use the
  OpenTelemetry GenAI names where they exist (`gen_ai.request.model`,
  `gen_ai.usage.input_tokens`, ...). Spans are exported only when
  `OTEL_EXPORTER_OTLP_ENDPOINT` is set. In the compose stack they show up in
  Jaeger nested under FastAPI's own `POST /v1/chat/completions` server span.

Metric labels come only from config (team, route, provider, model) or small
fixed sets, so cardinality is bounded by the config file. Nothing is labelled
by key, user or request.

A log line from the docker compose run (one per request; `downgraded_from: null`
omitted here):

```json
{"ts": "2026-11-09T15:46:44+0000", "level": "info", "msg": "request", "request_id": "gw-64a0060f31e44ba199b3c721",
 "team": "search", "requested_model": "chat-flaky", "route": "chat-flaky", "stream": false, "status": 200,
 "provider": "fake-a", "model": "fake-large", "attempts": 3, "fallbacks": 1, "cache": "bypass", "latency_ms": 0.3,
 "budget": "ok", "input_tokens": 5, "output_tokens": 10, "cost_usd": 0.00045, "finish_reason": "stop",
 "prompt_preview": "hi", "response_preview": "Fake reply from fake-large. You said: hi"}
```

## Project layout

```text
src/llm_gateway/
  app.py               FastAPI routes, error shape, uvicorn factory
  gateway.py           orchestration: prepare, budgets, cache, target chain, streaming
  config.py            YAML schema, env expansion, cross-reference validation
  budget.py            period ledger with reservations
  resilience.py        circuit breaker, full-jitter backoff
  cache.py             TTL + LRU response cache
  redaction.py         secret and PII rules
  pricing.py           cost from the configured price table
  metrics.py           Prometheus collectors
  telemetry.py         OpenTelemetry setup
  request_log.py       JSON request log
  providers/           base types, anthropic_provider, openai_provider, fake
config/                gateway.fake.yaml (offline), gateway.example.yaml (Claude)
deploy/                Prometheus scrape config, Grafana provisioning and dashboard
scripts/               demo.py (make demo), traffic.py (compose traffic generator)
tests/                 unit tests plus end-to-end tests over HTTP with fake providers
```
