# llm-gateway

An OpenAI-style HTTP gateway between your services and LLM providers
(Anthropic through the official SDK, any OpenAI-compatible endpoint, and a
deterministic fake). Teams call one endpoint with their own key; the gateway
picks the provider and model, retries and falls back, enforces per-team
budgets, redacts secrets and PII, and exports metrics and traces.

## Why I built this

Once more than one team calls LLM APIs, the same questions come up. Who spent
what? What happens when the provider returns 529 for ten minutes? Did someone
paste a customer's card number into a prompt, and is it now in our logs? I have
worked with this gateway pattern before, and this is a clean-room reference
implementation of it with no employer or client code. I kept it small (about
2,700 lines in the package) so each decision is visible and testable.

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and Python 3.12. Nothing below needs
an API key; it all runs against fake providers.

```bash
make install        # uv sync: runtime, OpenAI extra, dev tools
make test           # 95 tests, offline
make demo           # scripted walkthrough against an in-process gateway
```

Run it as a server and call it like any OpenAI-style endpoint:

```bash
make run            # http://localhost:8080, config/gateway.fake.yaml

curl -s localhost:8080/v1/chat/completions \
  -H 'authorization: Bearer gw-demo-search' \
  -H 'content-type: application/json' \
  -d '{"model": "chat-standard", "messages": [{"role": "user", "content": "hello"}]}'
```

For the full stack (gateway, Prometheus, Grafana with a provisioned dashboard,
Jaeger, and a synthetic traffic generator):

```bash
make compose-traffic   # or make compose-up without the traffic generator
# Grafana http://localhost:3000 (dashboard "LLM Gateway"), Prometheus :9090, Jaeger :16686
```

Host ports can be changed with `GATEWAY_PORT`, `PROMETHEUS_PORT`,
`GRAFANA_PORT` and `JAEGER_PORT`. To use Claude, copy `.env.example` to
`.env`, set `ANTHROPIC_API_KEY`, generate team keys with
`uv run llm-gateway new-key`, put the digests in `.env`, and set
`GATEWAY_CONFIG_FILE=gateway.example.yaml`.

## Should you build one?

Probably not. For most organisations I would start with something that already
exists. LiteLLM's proxy covers far more providers than this ever will and
already has virtual keys, per-team budgets, fallbacks, caching and spend
tracking. Cloud and API-management gateways (Cloudflare AI Gateway, the AI
policies in Kong or Azure API Management, and similar) give you caching, rate
limiting and analytics as managed features close to where your traffic already
flows. Their feature sets change quickly, so check current documentation rather
than trusting a comparison table.

Building makes sense when the semantics matter more than breadth: a budget
that must never be overshot under concurrency (most "check spend, then charge"
designs can overshoot), redaction that must happen inside your own boundary, or
a component on the critical path whose every failure mode the team needs to
own. This repo is a reference for those moving parts, not an argument for
running your own instead of LiteLLM.

A shared client library is the other alternative. It can retry and redact, but
it cannot hold a budget across services, keep provider keys away from callers,
or give you one place to change a route or watch error rates, and it has to be
upgraded in every service. The gateway costs a network hop (milliseconds next
to model latencies of seconds) and is a shared dependency, which is why it
keeps almost no state.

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

A request names a route alias (`chat-standard`) or a tier (`tier:economy`).
Each route is an ordered list of provider and model targets. Config holds only
SHA-256 digests of team keys, prices for every routable model (the gateway
refuses to start without them), and per-team soft and hard limits. Fields that
would change the meaning of the answer if dropped, such as `tools`, get a 400
rather than being ignored. The step-by-step lifecycle, API, response headers,
metrics and redaction rules are in [docs/REFERENCE.md](docs/REFERENCE.md).

## What the demo shows

`make demo`, abridged:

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

## Design decisions

**Reserve before you spend.** "Check spent < limit, then charge afterwards"
lets N concurrent requests overshoot by N times the largest request. The
gateway reserves the worst case first (estimated prompt tokens plus
`max_tokens`, priced at the most expensive target the route can fall back to)
and swaps it for the real cost afterwards. A test fires six concurrent requests
at a budget sized for two, and exactly two get through. The price is that a
request can be refused even though it would have fitted; the error says how
much is left and to lower `max_tokens`. Past the soft limit, a team can be
downgraded to a cheaper route instead. At more than one replica this ledger
has to move to a shared store, most likely Redis with an atomic
check-and-reserve script.

**One retry layer, full jitter.** Both SDKs are built with `max_retries=0`. If
the SDK and the gateway both retried, attempts would multiply during an outage,
which is exactly when you least want extra load, and the route deadline would
stop meaning anything. Backoff is `uniform(0, min(cap, base * 2^n))` so retries
from many callers spread out instead of arriving in waves. A long
`Retry-After` triggers a fallback rather than a wait. With more traffic I would
add a retry budget per team to cap amplification further.

**One breaker per target, not per route.** Breaker state describes an upstream
(provider plus model), so every route that uses it shares the same view and
nobody keeps hammering an endpoint another route has given up on. It counts
consecutive failures, which is simple and reacts fast. A failure-rate window
would treat a target that fails one call in ten more fairly, at the cost of
more state.

**Streams commit at the first token.** The HTTP status is held back until the
first chunk arrives, so a stream that cannot start still gets retries,
fallback, and a real 502 or 429. After the first token there is no fallback:
text the client has already seen cannot be taken back. The gateway sends an
SSE `error` event, leaves out `[DONE]`, records the failure on the breaker and
charges for what was delivered.

**Redact logs always, prompts only on request.** Logs are kept a long time and
widely readable, so previews and provider error text (which sometimes echoes
input) are always redacted, before truncation so a cut can never leave half a
secret. Redacting an outbound prompt changes its meaning, so that is opt-in per
team with `redact_outbound: true`. Responses to the caller are never touched,
and spans and metrics carry no text at all. It is regex with a Luhn check for
card numbers: best effort, not DLP.

**Cache only what was asked to be deterministic.** That means `temperature: 0`
or `x-gateway-cache: allow`. With `anthropic` 2.x (API version 2026-10-21)
Claude no longer accepts sampling parameters, so the gateway drops
`temperature` and says so in `x-gateway-ignored-params`; the cache is then
what actually makes a repeat identical. Entries are per team, because a shared
cache lets one team find out whether another sent an identical prompt.
Truncated, refused and streamed responses are not cached.

Cost is charged to the model that actually served the request, including after
a fallback. When Anthropic's server-side refusal fallback fires, that is an
approximation if part of the turn ran on the first model.

## Failure modes

| Failure | What the gateway does | What the caller sees |
|---|---|---|
| Provider 429/5xx/timeout, once | Retries the same target after full-jitter backoff | 200, `x-gateway-attempts: 2` |
| Provider down for a while | Retries, then falls back. After `failure_threshold` consecutive failures the breaker opens and the target is skipped (no timeout paid) until one half-open probe succeeds | 200 from the fallback target; `llm_gateway_circuit_state` goes to 2 |
| Provider asks for a long `Retry-After` | Falls back instead of waiting longer than the backoff cap | 200 from the next target |
| Bad credentials or unknown model at one provider | No retry, immediate fallback; counts towards the breaker | 200 from the next target |
| Malformed request (provider 400) | No retry, no fallback | 400 with a redacted message |
| Every target fails | Reservation released, nothing charged | 502 `upstream_unavailable` listing each target's failure |
| Route deadline reached | Stops retrying and falling back | 504 `deadline_exceeded` |
| Stream fails before the first token | Normal retry and fallback | 200 stream from the next target, or a proper 502 |
| Stream fails after the first token | No fallback; charged for what was delivered; breaker records the failure | An SSE `error` event and no `[DONE]` |
| Client disconnects mid-stream | Upstream stream closed, delivered text charged | n/a |
| Hard budget reached | Refused before any provider call | 429 `budget_exceeded` with `Retry-After` until the period resets |
| Gateway restarts | In-memory spend, cache and breaker state are lost | Budgets restart from zero for the period |

## Limitations

- Budget ledger, cache and breakers live in process memory. Several replicas
  each enforce their own copy of the budget, and a restart clears the period's
  spend. Fine for one instance, not for real money controls across replicas.
- Text chat only: no tool calling, images, JSON mode, embeddings or the
  Responses API. Unsupported fields are refused.
- No requests-per-second limit separate from budgets.
- Pre-call token estimates are four characters per token and only size
  reservations. Settled spend uses the provider's reported usage, except for an
  interrupted stream with no usage report.
- Prices are whatever the config says. The example file's Anthropic prices
  were copied on 2026-10-06; check them.
- No test calls a real provider. The Anthropic adapter is unit-tested with SDK
  exception objects, and the OpenAI adapter against the SDK's types and error
  classes.

Beyond a shared ledger, the things I would add next are prompt caching for
long shared system prompts, tool-call pass-through, and an eval step that
samples traffic after a route change so a cheaper model cannot quietly lower
quality.

## Development

`make check` runs ruff, `mypy --strict`, the tests, and config and dashboard
validation; CI runs the same plus `make demo`, `docker compose config` and an
image build. `make help` lists every target. See
[CONTRIBUTING.md](CONTRIBUTING.md). MIT licence, see [LICENSE](LICENSE).
