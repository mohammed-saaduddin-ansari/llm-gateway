# llm-gateway

An OpenAI-style HTTP gateway that sits between your services and several LLM providers (Anthropic through the official SDK, any OpenAI-compatible endpoint as an option, and a deterministic fake). It handles per-team API keys, routing by model alias or cost tier, retries with jittered backoff, fallback with a circuit breaker, hard and soft per-team budgets, redaction of PII and secrets, a response cache for deterministic requests, streaming pass-through, Prometheus metrics and OpenTelemetry traces.

This is a clean-room reference implementation of a pattern I have worked with in production. It contains no employer or client code.

## Why it matters

Once more than one team calls LLM APIs, the same questions keep coming up. Who spent what? What happens when the provider returns 529 for ten minutes? Did someone paste a customer's card number into a prompt, and is it now sitting in our logs? Can we swap a model without changing twelve services? Answering those inside every service means duplicated retry logic, keys handed out everywhere, and cost data you can't get at. A gateway answers them once, in one place you can observe, at the cost of one more network hop and one more thing to run.

## 60-second quickstart

You need [uv](https://docs.astral.sh/uv/) and Python 3.12. No API key is needed: everything below uses the fake providers.

```bash
make install        # uv sync: runtime, OpenAI extra, dev tools
make test           # 95 tests, offline
make demo           # scripted walkthrough against an in-process gateway
```

To run it as a server and call it like any OpenAI-style endpoint:

```bash
make run            # http://localhost:8080, config/gateway.fake.yaml

curl -s localhost:8080/v1/chat/completions \
  -H 'authorization: Bearer gw-demo-search' \
  -H 'content-type: application/json' \
  -d '{"model": "chat-standard", "messages": [{"role": "user", "content": "hello"}]}'
```

The full stack (gateway, Prometheus, Grafana with a provisioned dashboard, Jaeger for traces, and an optional traffic generator):

```bash
docker compose --profile traffic up --build -d
# Grafana http://localhost:3000 (dashboard "LLM Gateway"), Prometheus :9090, Jaeger :16686
```

Host ports can be changed with `GATEWAY_PORT`, `PROMETHEUS_PORT`, `GRAFANA_PORT` and `JAEGER_PORT`.

To use Claude, copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, generate team keys with `uv run llm-gateway new-key`, put the digests in `.env`, and set `GATEWAY_CONFIG_FILE=gateway.example.yaml`.

## Architecture

```mermaid
flowchart LR
    subgraph Callers
        A[service A]
        B[service B]
    end
    A -- "Bearer team key" --> GW
    B -- "Bearer team key" --> GW

    subgraph GW[llm-gateway]
        direction TB
        AUTH[auth: key digest to team] --> PREP[route by alias or tier<br/>soft-limit downgrade<br/>outbound redaction]
        PREP --> HARD{hard budget}
        HARD -- over --> R429[429 + Retry-After]
        HARD -- ok --> CACHE{cache<br/>deterministic only}
        CACHE -- hit --> OUT[response]
        CACHE -- miss --> RES[reserve worst-case cost]
        RES --> CHAIN[target chain:<br/>breaker, timeout, retry with jitter, fallback]
        CHAIN --> SETTLE[settle actual cost]
        SETTLE --> OUT
    end

    CHAIN --> P1[Anthropic API<br/>official SDK]
    CHAIN --> P2[OpenAI-compatible API<br/>optional]
    CHAIN --> P3[fake provider<br/>tests and demo]

    GW -. /metrics .-> PROM[Prometheus] --> GRAF[Grafana]
    GW -. OTLP .-> JAEGER[Jaeger]
    GW -. JSON lines, redacted .-> LOGS[stdout logs]
```

## How it works

A request to `POST /v1/chat/completions` goes through these steps, in `src/llm_gateway/gateway.py`:

1. **Authenticate.** The bearer key is hashed with SHA-256 and looked up. Config only holds digests. Keys are random 256-bit tokens, not passwords, so a fast hash is enough. The key is checked before the body is parsed, so an unauthenticated caller gets nothing back about the schema.
2. **Prepare.** `model` is either a route alias (`chat-standard`) or a tier (`tier:economy`, which means the first route of that tier). The route's tier must be in the team's `allowed_tiers`. Fields that would change the meaning of the answer if dropped (`tools`, `response_format`, `n > 1` and so on) get a 400. Unknown harmless fields are ignored and named in `x-gateway-ignored-params`.
3. **Soft limit.** A team with `on_soft_limit: downgrade` is moved to the route's `downgrade_to` in two cases: it is past its soft limit, or the requested route's worst case would no longer fit under the hard limit. Otherwise it gets `x-gateway-budget: soft` as a warning.
4. **Hard limit and cache.** A team at its hard limit is refused, cache hits included, so what callers see does not depend on what happens to be cached. A deterministic request (see below) is then looked up in the cache.
5. **Reserve.** The worst case (estimated prompt tokens plus `max_tokens`, priced at the most expensive target the route can fall back to) is reserved against the hard limit. If it does not fit, the caller gets a 429 that says how much is left.
6. **Target chain.** Targets are tried in route order. A target whose breaker is open is skipped. Each attempt gets `min(provider timeout, time left before the route deadline)`. Errors are sorted into three kinds:
   - *transient* (429, 5xx, timeouts, connection errors): retry the same target with full-jitter backoff, honouring `Retry-After` when it fits under the cap, then fall back;
   - *unavailable* (401, 403, 404): no retry, fall back at once;
   - *client* (400, 413, 422): returned to the caller straight away, since every target would reject the request.
7. **Settle.** The reservation is swapped for the real cost, worked out from the provider's reported usage and the price of the model that actually served the request.
8. **Record.** Prometheus counters and histograms, one JSON log line, and span attributes are written.

Streaming uses the same chain, with one extra rule explained under design decisions.

### API surface

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completions, text only, streaming or not (OpenAI request and response shape) |
| `GET /v1/models` | Route aliases the caller's team may use |
| `GET /v1/usage` | The caller's spend, reservations and limits for the current period |
| `GET /healthz`, `GET /readyz` | Liveness; readiness plus each target's breaker state |
| `GET /metrics` | Prometheus exposition (unauthenticated: keep it on an internal network) |

Response headers: `x-request-id`, `x-gateway-route`, `x-gateway-provider`, `x-gateway-model`, `x-gateway-attempts`, `x-gateway-cache` (`hit`/`miss`/`bypass`), `x-gateway-budget` (`ok`/`soft`/`hard`), `x-gateway-downgraded-from`, `x-gateway-ignored-params`.

### Configuration

There is one YAML file (`config/gateway.fake.yaml` for offline use, `config/gateway.example.yaml` for Claude). `${VAR}` and `${VAR:-default}` are expanded from the environment, so model ids and key digests can change per environment. Start-up validation is strict. An unknown provider, a duplicate key digest, or a routable model without a price is an error, because a budget cannot be enforced on a model whose cost is unknown. `uv run llm-gateway check-config <path>` validates a file and prints the route chains.

The **cost table is configuration**. The example file lists Anthropic's published prices as of 2026-10-06, with a note to check them before trusting the budget numbers. The fake models have made-up prices. Tiered and long-context pricing are not modelled.

## Example output

Output of `make demo`, abridged (the full run also prints a log line and some metric series):

```text
== 2. Deterministic request twice: second is served from cache =======
200 route=chat-standard served_by=fake-a/fake-large attempts=1 cache=miss budget=ok
200 route=chat-standard served_by=fake-a/fake-large attempts=0 cache=hit budget=ok

== 3. Primary target down: retry, fall back, then the breaker opens ==
200 route=chat-flaky served_by=fake-a/fake-large attempts=3 cache=bypass budget=ok
200 route=chat-flaky served_by=fake-a/fake-large attempts=3 cache=bypass budget=ok
200 route=chat-flaky served_by=fake-a/fake-large attempts=1 cache=bypass budget=ok
circuits: {..., 'fake-down/fake-large': 'open'}

== 5. Outbound redaction (team batch has redact_outbound: true) ======
caller sent:       Email jane.doe@example.com, card 4111 1111 1111 1111, key AKIAABCDEFGHIJKLMNOP.
provider received: Email [REDACTED:email], card [REDACTED:card_number], key [REDACTED:aws_access_key].

== 6. Budgets: team ops (soft $0.003 -> downgrade, hard $0.005) ======
default max_tokens (512): 200 route=chat-economy served_by=fake-a/fake-small ... downgraded_from=chat-standard
#00 max_tokens=64: 200 route=chat-standard served_by=fake-a/fake-large attempts=1 cache=bypass budget=ok
#04 max_tokens=64: 200 route=chat-economy served_by=fake-a/fake-small ... downgraded_from=chat-standard
#30 max_tokens=64: 429 budget_exceeded: request could cost up to $0.000266; team ops has $0.000216 left this period (lower max_tokens to fit)
ops spent $0.004784 of $0.005 hard limit, reserved $0.0

== 7. Tool or function calling is refused, not silently dropped ======
400 unsupported_parameter: not supported: ['tools']
```

A log line from the docker compose run (one per request; `downgraded_from: null` omitted here):

```json
{"ts": "2026-11-09T15:46:44+0000", "level": "info", "msg": "request", "request_id": "gw-64a0060f31e44ba199b3c721",
 "team": "search", "requested_model": "chat-flaky", "route": "chat-flaky", "stream": false, "status": 200,
 "provider": "fake-a", "model": "fake-large", "attempts": 3, "fallbacks": 1, "cache": "bypass", "latency_ms": 0.3,
 "budget": "ok", "input_tokens": 5, "output_tokens": 10, "cost_usd": 0.00045, "finish_reason": "stop",
 "prompt_preview": "hi", "response_preview": "Fake reply from fake-large. You said: hi"}
```

## Design decisions and trade-offs

### Why a gateway at all

The alternative is a shared client library. A library can retry and redact, but it can't hold a budget across services, can't keep provider keys away from callers, and can't give one place to change a route or watch error rates. It also has to be upgraded in every service. The gateway centralises the things that need a shared view (keys, spend, breaker state, metrics) and leaves prompt logic in the services. The cost is a hop, typically a few milliseconds next to model latencies of seconds. It is also a shared dependency that can take everyone down, so it is kept stateless apart from the in-memory ledger and cache (see limitations).

### Build or buy, honestly

For most organisations, I would start by adopting something that already exists:

- **LiteLLM** (open source proxy) covers a very wide range of providers and already has virtual keys, per-key and per-team budgets, fallbacks, caching and spend tracking. If you need many providers quickly, it is hard to beat, and building your own mostly means owning maintenance you could have avoided.
- **Cloud and API-management gateways** (for example Cloudflare AI Gateway, or the AI and GenAI policies in Kong, Azure API Management and similar products) give you caching, rate limiting, logging and analytics as managed features, close to where your traffic already flows. Feature sets change quickly, so check current documentation rather than trusting a comparison table.

Building makes sense when the semantics matter more than breadth. Examples: budgets that must never be overshot under concurrency (most "check spend, then charge" designs can overshoot), redaction that must happen inside your own boundary before data leaves, or a team that needs to understand and own every failure mode of a component on the critical path. This repo is deliberately small (under 3,000 lines of Python in the package, docstrings included), so each of those decisions is visible and testable. It is a reference for the moving parts, not a claim that you should run your own instead of LiteLLM.

### Where redaction happens

| Place | Redacted? | Why |
|---|---|---|
| Logs (prompt and response previews, provider error text) | Always, then truncated | Logs are kept for a long time and widely readable. Redaction runs before truncation so a cut can never leave half a secret. Provider errors are included because they sometimes echo input back. |
| Outbound prompt to the provider | Only for teams with `redact_outbound: true` | Redacting a prompt changes its meaning, so it is opt-in per team, for teams whose data must not leave. The cache key is computed after redaction, so it stays consistent. |
| Responses to the caller | Never | It is the caller's own data. |
| Spans and metrics | Not needed | They never carry prompt or response text, only metadata. |

The rules are regular expressions run in order (`src/llm_gateway/redaction.py`): private keys, Anthropic/OpenAI/AWS/GitHub/Slack credentials, JWTs, bearer tokens, `password=`-style assignments, email addresses, card numbers (with a Luhn check so order numbers are left alone), `+`-prefixed phone numbers and IPv4 addresses. This is best effort, not DLP (data loss prevention): it will miss names, addresses and secrets with no recognisable shape.

### Failure modes

| Failure | What the gateway does | What the caller sees |
|---|---|---|
| Provider 429/5xx/timeout, once | Retries the same target after full-jitter backoff | 200, `x-gateway-attempts: 2` |
| Provider down for a while | Retries, then falls back. After `failure_threshold` consecutive failures the breaker opens and the target is skipped (no timeout paid) until one half-open probe succeeds | 200 from the fallback target; `llm_gateway_circuit_state` goes to 2 |
| Provider asks for a long `Retry-After` | Falls back instead of waiting longer than the backoff cap | 200 from the next target |
| Bad credentials or unknown model at one provider | No retry, immediate fallback; counts towards the breaker | 200 from the next target |
| Malformed request (provider 400) | No retry, no fallback | 400 with a redacted message |
| Every target fails | Reservation released, nothing charged | 502 `upstream_unavailable` listing each target's failure |
| Route deadline reached | Stops retrying and falling back | 504 `deadline_exceeded` |
| Stream fails before the first token | Normal retry and fallback; HTTP status not yet sent | 200 stream from the next target, or a proper 502 |
| Stream fails after the first token | No fallback (text already sent can't be taken back); charged for what was delivered; breaker records the failure | An SSE `error` event and no `[DONE]` |
| Client disconnects mid-stream | Upstream stream closed, delivered text charged | n/a |
| Hard budget reached | Refused before any provider call | 429 `budget_exceeded` with `Retry-After` until the period resets |
| Gateway restarts | In-memory spend, cache and breaker state are lost | Budgets restart from zero for the period (see limitations) |

### Other choices

- **One retry layer.** Both SDKs are built with `max_retries=0`. If the SDK and the gateway both retried, a single request could turn into attempts times SDK retries calls during an outage, which is exactly when you least want extra load.
- **Full jitter** (`uniform(0, min(cap, base * 2^n))`) spreads retries from many callers out over time instead of sending them in waves.
- **Breaker per target, not per route.** Breaker state describes an upstream (provider plus model), so every route that uses it shares the same view. It counts consecutive failures, which is simple and reacts fast. A failure-rate window would treat a target that fails one call in ten more fairly, at the cost of more state.
- **Reservations for hard limits.** "Check spent < limit, then charge afterwards" lets N concurrent requests overshoot by N times the largest request. Reserving the worst case first makes the hard limit a real ceiling (there is a test that fires six concurrent requests at a budget sized for two). The price is that a request can be refused even though it would have fitted, and the error message tells the caller to lower `max_tokens`.
- **Cache only what was asked to be deterministic.** That means `temperature: 0`, or `x-gateway-cache: allow`. With `anthropic` 2.x (API version 2026-10-21) sampling parameters are no longer accepted, so the gateway drops `temperature` for Claude and says so in `x-gateway-ignored-params`. The cache is then what actually makes a repeated request deterministic. Entries are per team by default, because a shared cache lets one team find out whether another team sent an identical prompt. Truncated, refused and streamed responses are not cached.
- **Cost is charged to the model that served the request**, including after a fallback. The Anthropic adapter enables the server-side refusal fallback (`fallbacks: "default"`) on models that support it. When it fires, the response names the model that answered and cost is charged to that model, which is an approximation if part of the turn ran on the first model.
- **Metric labels come only from config** (team, route, provider, model) or small fixed sets, so cardinality is bounded by the config file. Nothing is labelled by key, user or request.

## Observability

- **Metrics** (`/metrics`, all prefixed `llm_gateway_`): requests by team/route/status/cache, end-to-end latency, provider attempt latency, time to first token, tokens by direction, cost in USD, provider errors by kind, retries, fallbacks, breaker state and skips, budget spend, limits, rejections and downgrades, redaction matches, stream interruptions.
- **Dashboard**: `deploy/grafana/dashboards/llm-gateway.json` (19 panels, filterable by team), provisioned automatically by docker compose.
- **Traces**: one `gateway.request` span per request with a child `gateway.attempt` span per provider attempt. Attributes use the OpenTelemetry GenAI names where they exist (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, ...). Spans are exported only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. In the compose stack they show up in Jaeger nested under FastAPI's own `POST /v1/chat/completions` server span.

## Limitations

- **Single replica state.** The budget ledger, cache and breakers live in process memory. Run several replicas and each one enforces its own copy of the budget, and a restart clears the period's spend. This is fine for a single instance or a demo, not for a multi-replica deployment that needs real money controls.
- **Text chat only.** No tool calling, images, JSON mode, embeddings or the Responses API. Unsupported fields are refused, not ignored.
- **Token estimates before the call are a heuristic** (four characters per token), used only to size reservations. Settled spend always uses the provider's reported usage, except for an interrupted stream with no usage report, where delivered text is estimated.
- **Redaction is regex-based** and will miss unstructured PII.
- **Prices are whatever the config says.** The gateway can't know if they are current.
- **The OpenAI adapter is tested against the SDK's types and error classes, not against a live endpoint.** The Anthropic adapter's request translation and error mapping are unit-tested with SDK exception objects; no test calls the real API.
- **No rate limiting** (requests per second) separate from budgets.

## Roadmap

- A shared store for budgets and cache (Redis with an atomic check-and-reserve script) so limits hold across replicas and restarts.
- A per-team requests-per-second limit and a retry budget, to cap amplification during incidents.
- Prompt caching (`cache_control`) for Anthropic routes with long shared system prompts.
- Tool calling pass-through with schema translation.
- A failure-rate breaker option and hedged requests for latency-sensitive routes.
- An eval hook that samples live traffic for quality checks after a route change.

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

## Development

```bash
make check          # ruff, ruff format --check, mypy --strict, pytest, config + dashboard validation
make help           # all targets
```

CI (`.github/workflows/ci.yml`) runs the same checks plus `make demo`, `docker compose config` and an image build. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT, see [LICENSE](LICENSE).
