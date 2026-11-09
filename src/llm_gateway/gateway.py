"""Request orchestration: auth, routing, budgets, cache, retries, fallback, streaming.

Order of operations for one request:

1. authenticate        API key -> team (401)
2. prepare             resolve alias or tier -> route, check the tier is allowed
                       (403), soft-limit downgrade, validate max_tokens, apply
                       outbound redaction if the team asks for it, decide cacheability
3. hard budget check   a team at its hard limit is refused, cache hits included (429)
4. cache lookup        non-streaming deterministic requests only
5. reserve budget      worst-case cost and tokens for this request (429)
6. target chain        for each target in route order: skip if its breaker is
                       open; try up to max_attempts with jittered backoff; a
                       client error stops everything; anything else falls back
7. settle              replace the reservation with actual usage and cost
8. record              metrics, one structured log line, span attributes

Streaming follows the same path, with one rule: fallback is only possible
before the first token is sent. The chain's unit of success for a stream is
"received the first chunk"; once a chunk has gone to the client the gateway is
committed to that target, and a later failure ends the stream with an error
event (there is no way to retract text the client has already seen).
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from opentelemetry.trace import Span, Status, StatusCode

from llm_gateway.budget import BudgetExceeded, BudgetLedger, Reservation
from llm_gateway.cache import ResponseCache, cache_key
from llm_gateway.config import GatewayConfig, RouteConfig, Target, TeamConfig, hash_key
from llm_gateway.metrics import GatewayMetrics
from llm_gateway.pricing import cost_usd, worst_case_usd
from llm_gateway.providers import (
    ErrorKind,
    Message,
    Provider,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    StreamChunk,
    StreamEnd,
    TextDelta,
    Usage,
    build_providers,
)
from llm_gateway.redaction import preview, redact, redact_text
from llm_gateway.request_log import log_request
from llm_gateway.resilience import BreakerState, CircuitBreaker, backoff_delay
from llm_gateway.schemas import UNSUPPORTED_FIELDS, ChatCompletionRequest
from llm_gateway.telemetry import tracer
from llm_gateway.tokens import estimate_prompt_tokens, estimate_tokens


class GatewayError(Exception):
    """An error returned to the caller in the OpenAI error shape."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.error_type = error_type
        self.headers = headers or {}

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.error_type, "code": self.code}}


@dataclass
class Prepared:
    request_id: str
    team: TeamConfig
    route: RouteConfig
    requested_model: str
    messages: tuple[Message, ...]
    max_tokens: int
    temperature: float | None
    top_p: float | None
    stop: tuple[str, ...]
    stream: bool
    include_usage: bool
    prompt_tokens_est: int
    started: float
    ignored_params: list[str] = field(default_factory=list)
    downgraded_from: str | None = None
    cache_key: str | None = None
    cache_status: str = "bypass"
    budget_state: str = "ok"

    def provider_request(self, model: str) -> ProviderRequest:
        return ProviderRequest(
            model=model,
            messages=self.messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stop=self.stop,
            effort=self.route.effort,
        )


@dataclass
class ChainResult[T]:
    value: T
    target: Target
    attempts: int
    fallbacks: int


@dataclass
class Completion:
    body: dict[str, Any]
    headers: dict[str, str]


StreamOpen = tuple[AsyncGenerator[StreamChunk, None], StreamChunk]


class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        providers: dict[str, Provider] | None = None,
        *,
        metrics: GatewayMetrics | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self.providers = providers if providers is not None else build_providers(config)
        missing = set(config.providers) - set(self.providers)
        if missing:
            raise ValueError(f"no provider instance for: {sorted(missing)}")
        self.metrics = metrics or GatewayMetrics()
        self._clock = clock
        self._monotonic = monotonic
        self._sleep = sleep
        self._rng = rng or random.Random()  # noqa: S311 - jitter, not security
        self._teams_by_digest = {d: t for t in config.teams for d in t.api_key_sha256}
        self.budgets = BudgetLedger(config.teams, clock=clock)
        self.cache = ResponseCache(
            ttl_s=config.cache.ttl_s, max_entries=config.cache.max_entries, clock=monotonic
        )
        self.breakers: dict[str, CircuitBreaker] = {}
        for route in config.routes:
            for target in route.targets:
                if target.key not in self.breakers:
                    self.breakers[target.key] = self._make_breaker(target)
        for team in config.teams:
            if team.budget is not None:
                for kind, value in (("soft", team.budget.soft_usd), ("hard", team.budget.hard_usd)):
                    if value is not None:
                        self.metrics.budget_limit.labels(team.name, kind).set(value)
            self.metrics.budget_spend.labels(team.name).set(0)

    def _make_breaker(self, target: Target) -> CircuitBreaker:
        gauge = self.metrics.breaker_state.labels(target.provider, target.model)
        gauge.set(BreakerState.CLOSED)
        cfg = self.config.resilience.breaker
        return CircuitBreaker(
            failure_threshold=cfg.failure_threshold,
            reset_timeout_s=cfg.reset_timeout_s,
            clock=self._monotonic,
            on_change=lambda state: gauge.set(state),
        )

    # ------------------------------------------------------------------ auth

    def authenticate(self, authorization: str | None) -> TeamConfig:
        if not authorization or not authorization.lower().startswith("bearer "):
            self.metrics.requests.labels("_unauthenticated", "", "401", "bypass").inc()
            raise GatewayError(
                401,
                "missing_api_key",
                "send the API key as 'Authorization: Bearer <key>'",
                error_type="authentication_error",
            )
        team = self._teams_by_digest.get(hash_key(authorization[7:].strip()))
        if team is None:
            self.metrics.requests.labels("_unauthenticated", "", "401", "bypass").inc()
            raise GatewayError(
                401, "invalid_api_key", "invalid API key", error_type="authentication_error"
            )
        return team

    # --------------------------------------------------------------- prepare

    def resolve_route(self, team: TeamConfig, model: str) -> RouteConfig:
        if model.startswith("tier:"):
            route = self.config.route_for_tier(model.removeprefix("tier:"))
        else:
            route = self.config.route(model)
        if route is None:
            raise GatewayError(
                404, "model_not_found", f"unknown model alias {model!r}; see GET /v1/models"
            )
        if route.tier not in team.allowed_tiers:
            raise GatewayError(
                403,
                "tier_not_allowed",
                f"team {team.name} may not use tier {route.tier!r}",
                error_type="permission_error",
            )
        return route

    def allowed_routes(self, team: TeamConfig) -> list[RouteConfig]:
        return [r for r in self.config.routes if r.tier in team.allowed_tiers]

    def prepare(
        self, team: TeamConfig, body: ChatCompletionRequest, cache_header: str | None = None
    ) -> Prepared:
        unsupported = sorted(UNSUPPORTED_FIELDS.intersection(body.extra_fields()))
        if unsupported:
            raise GatewayError(400, "unsupported_parameter", f"not supported: {unsupported}")
        if body.n is not None and body.n > 1:
            raise GatewayError(400, "unsupported_parameter", "n > 1 is not supported")

        route = self.resolve_route(team, body.model)
        requested_max = body.max_completion_tokens or body.max_tokens
        budget_state = self.budgets.state(team.name)
        prompt_tokens_est = estimate_prompt_tokens(m.text() for m in body.messages)
        downgraded_from: str | None = None
        if team.budget is not None and team.budget.on_soft_limit == "downgrade":
            # Downgrade once past the soft limit, and also when the requested route's
            # worst case no longer fits under the hard limit but a cheaper one might.
            max_here = requested_max or route.max_tokens_default
            worst = worst_case_usd(self.config, route, prompt_tokens_est, max_here)
            squeezed = not self.budgets.fits(team.name, worst, prompt_tokens_est + max_here)
            if (budget_state != "ok" or squeezed) and route.downgrade_to is not None:
                cheaper = self.config.route(route.downgrade_to)
                if cheaper is not None and cheaper.tier in team.allowed_tiers:
                    self.metrics.downgrades.labels(team.name, route.alias, cheaper.alias).inc()
                    downgraded_from, route = route.alias, cheaper

        max_tokens = requested_max or route.max_tokens_default
        if max_tokens > route.max_tokens_limit:
            raise GatewayError(
                400,
                "max_tokens_too_large",
                f"max_tokens {max_tokens} exceeds the limit of {route.max_tokens_limit} "
                f"for {route.alias}",
            )

        messages: list[Message] = []
        for m in body.messages:
            text = m.text()
            if team.redact_outbound:
                text, counts = redact(text)
                for rule, n in counts.items():
                    self.metrics.redactions.labels(rule, "outbound").inc(n)
            role = "system" if m.role == "developer" else m.role
            messages.append(Message(role, text))

        prepared = Prepared(
            request_id="gw-" + uuid.uuid4().hex[:24],
            team=team,
            route=route,
            requested_model=body.model,
            messages=tuple(messages),
            max_tokens=max_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            stop=body.stop_list(),
            stream=body.stream,
            include_usage=bool(body.stream_options and body.stream_options.include_usage),
            prompt_tokens_est=estimate_prompt_tokens(m.content for m in messages),
            started=self._monotonic(),
            ignored_params=[f for f in body.extra_fields() if f not in UNSUPPORTED_FIELDS],
            downgraded_from=downgraded_from,
            budget_state=budget_state,
        )
        if self._cacheable(prepared, cache_header):
            prepared.cache_status = "miss"
            prepared.cache_key = cache_key(
                {
                    "scope": team.name if self.config.cache.scope == "team" else "*",
                    "route": route.alias,
                    "targets": route.fingerprint(),
                    "messages": [[m.role, m.content] for m in prepared.messages],
                    "max_tokens": prepared.max_tokens,
                    "temperature": prepared.temperature,
                    "top_p": prepared.top_p,
                    "stop": list(prepared.stop),
                }
            )
        return prepared

    def _cacheable(self, p: Prepared, cache_header: str | None) -> bool:
        """Cache only what the caller marked as deterministic.

        ``temperature: 0`` is the conventional way to ask for repeatable output;
        ``x-gateway-cache: allow`` opts in explicitly; ``bypass`` opts out.
        Streams are never cached.
        """
        header = (cache_header or "").lower()
        if not self.config.cache.enabled or not p.route.cache or p.stream or header == "bypass":
            return False
        return p.temperature == 0 or header == "allow"

    # ----------------------------------------------------------- the chain

    async def _run_chain[T](
        self, p: Prepared, op: Callable[[Provider, ProviderRequest], Awaitable[T]]
    ) -> ChainResult[T]:
        resilience = self.config.resilience
        deadline = p.started + p.route.deadline_s
        attempts = 0
        fallbacks = 0
        failures: list[str] = []
        previous: Target | None = None

        for target in p.route.targets:
            if previous is not None:
                fallbacks += 1
                self.metrics.fallbacks.labels(p.route.alias, previous.key, target.key).inc()
            previous = target
            breaker = self.breakers[target.key]
            if not breaker.allow():
                self.metrics.breaker_rejections.labels(target.provider, target.model).inc()
                failures.append(f"{target.key}: circuit open")
                continue

            provider = self.providers[target.provider]
            request = p.provider_request(target.model)
            timeout_cap = self.config.providers[target.provider].timeout_s

            for attempt in range(resilience.max_attempts_per_target):
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    raise GatewayError(
                        504,
                        "deadline_exceeded",
                        f"route deadline of {p.route.deadline_s}s exceeded; "
                        f"failures: {'; '.join(failures) or 'none'}",
                        error_type="api_error",
                    )
                timeout = min(timeout_cap, remaining)
                attempts += 1
                started = self._monotonic()
                with tracer.start_as_current_span(
                    "gateway.attempt",
                    attributes={
                        "gateway.provider": target.provider,
                        "gen_ai.request.model": target.model,
                        "gateway.attempt": attempts,
                    },
                ) as span:
                    try:
                        value = await asyncio.wait_for(op(provider, request), timeout)
                    except TimeoutError:
                        err = ProviderError(
                            ErrorKind.TRANSIENT, f"no response within {timeout:.2f}s"
                        )
                    except ProviderError as exc:
                        err = exc
                    else:
                        breaker.record_success()
                        self.metrics.provider_latency.labels(
                            target.provider, target.model, "ok"
                        ).observe(self._monotonic() - started)
                        return ChainResult(value, target, attempts, fallbacks)
                    span.set_status(Status(StatusCode.ERROR, err.kind.value))
                    span.set_attribute("gateway.error_kind", err.kind.value)

                self.metrics.provider_latency.labels(
                    target.provider, target.model, err.kind.value
                ).observe(self._monotonic() - started)
                self.metrics.provider_errors.labels(
                    target.provider, target.model, err.kind.value
                ).inc()
                message = redact_text(err.message)

                if err.kind is ErrorKind.CLIENT:
                    # The provider answered; it is healthy. The request is the problem,
                    # and every other target would reject it too.
                    breaker.record_success()
                    raise GatewayError(400, "upstream_rejected_request", message)

                breaker.record_failure()
                failures.append(f"{target.key}: {message}")
                last_attempt = attempt + 1 >= resilience.max_attempts_per_target
                if err.kind is ErrorKind.UNAVAILABLE or last_attempt or not breaker.allow():
                    break
                if err.retry_after_s is not None and err.retry_after_s > resilience.backoff_cap_s:
                    break  # the provider asked for a longer pause than we will wait; fall back
                delay = backoff_delay(
                    attempt,
                    base_s=resilience.backoff_base_s,
                    cap_s=resilience.backoff_cap_s,
                    rng=self._rng,
                    retry_after_s=err.retry_after_s,
                )
                if self._monotonic() + delay >= deadline:
                    break
                self.metrics.retries.labels(target.provider, target.model).inc()
                await self._sleep(delay)

        raise GatewayError(
            502,
            "upstream_unavailable",
            "all targets failed: " + "; ".join(failures),
            error_type="api_error",
        )

    # ------------------------------------------------------------- budgets

    def _budget_error(self, p: Prepared, exc: BudgetExceeded) -> GatewayError:
        self.metrics.budget_rejections.labels(p.team.name).inc()
        error = GatewayError(
            429,
            "budget_exceeded",
            exc.message,
            error_type="insufficient_quota",
            headers={"retry-after": str(exc.retry_after_s)},
        )
        self._record(p, status=429, error=error.message)
        return error

    def _reserve(self, p: Prepared) -> Reservation:
        try:
            self.budgets.check_hard(p.team.name)
            usd = worst_case_usd(self.config, p.route, p.prompt_tokens_est, p.max_tokens)
            return self.budgets.reserve(p.team.name, usd, p.prompt_tokens_est + p.max_tokens)
        except BudgetExceeded as exc:
            raise self._budget_error(p, exc) from exc

    def _settle(self, p: Prepared, reservation: Reservation, target: Target, usage: Usage) -> float:
        cost = cost_usd(self.config.price(target), usage)
        self.budgets.settle(reservation, cost, usage.total_tokens)
        team = p.team.name
        m = self.metrics
        m.cost.labels(team, target.provider, target.model).inc(cost)
        for direction, n in (
            ("input", usage.input_tokens),
            ("output", usage.output_tokens),
            ("cache_read", usage.cache_read_tokens),
            ("cache_write", usage.cache_write_tokens),
        ):
            if n:
                m.tokens.labels(team, target.provider, target.model, direction).inc(n)
        m.budget_spend.labels(team).set(self.budgets.snapshot(team).spent_usd)
        return cost

    # -------------------------------------------------------- non-streaming

    async def complete(self, p: Prepared) -> Completion:
        with tracer.start_as_current_span("gateway.request") as span:
            self._annotate(span, p)
            if p.cache_key is not None:
                # A team at its hard limit is refused even on a cache hit, so the
                # behaviour callers see does not depend on what happens to be cached.
                try:
                    self.budgets.check_hard(p.team.name)
                except BudgetExceeded as exc:
                    raise self._budget_error(p, exc) from exc
                hit = self.cache.get(p.cache_key)
                if hit is not None:
                    p.cache_status = "hit"
                    span.set_attribute("gateway.cache", "hit")
                    response = hit.response
                    target = Target(provider=hit.provider, model=response.model)
                    self._record(p, status=200, target=target, response=response, cost=0.0)
                    return Completion(
                        self._body(p, response), self._headers(p, target, response, attempts=0)
                    )

            reservation = self._reserve(p)
            try:
                result = await self._run_chain(p, lambda prov, req: prov.complete(req))
            except GatewayError as exc:
                self.budgets.release(reservation)
                span.set_status(Status(StatusCode.ERROR, exc.code))
                self._record(p, status=exc.status, error=exc.message)
                raise
            except BaseException:
                self.budgets.release(reservation)
                raise

            response = result.value
            cost = self._settle(p, reservation, result.target, response.usage)
            if p.cache_key is not None and response.finish_reason == "stop":
                self.cache.put(p.cache_key, response, result.target.provider)
            span.set_attribute("gen_ai.response.model", response.model)
            span.set_attribute("gen_ai.usage.input_tokens", response.usage.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", response.usage.output_tokens)
            span.set_attribute("gateway.cost_usd", cost)
            self._record(
                p,
                status=200,
                target=result.target,
                response=response,
                cost=cost,
                attempts=result.attempts,
                fallbacks=result.fallbacks,
            )
            return Completion(
                self._body(p, response),
                self._headers(p, result.target, response, attempts=result.attempts),
            )

    # ------------------------------------------------------------ streaming

    async def open_stream(self, p: Prepared) -> tuple[dict[str, str], AsyncIterator[bytes]]:
        """Run the chain up to the first chunk, then hand back headers and an SSE body.

        Everything that can still fall back happens here, before the HTTP status
        is sent, so a stream that cannot start gets a proper 429/502/504.
        """
        span = tracer.start_span("gateway.request")
        self._annotate(span, p)
        try:
            reservation = self._reserve(p)
        except GatewayError:
            span.end()
            raise

        async def open_op(provider: Provider, request: ProviderRequest) -> StreamOpen:
            stream = provider.stream(request)
            try:
                first = await anext(stream)
            except BaseException:
                await stream.aclose()
                raise
            return stream, first

        try:
            result = await self._run_chain(p, open_op)
        except BaseException as exc:
            self.budgets.release(reservation)
            if isinstance(exc, GatewayError):
                span.set_status(Status(StatusCode.ERROR, exc.code))
                self._record(p, status=exc.status, error=exc.message)
            span.end()
            raise

        headers = self._headers(p, result.target, None, attempts=result.attempts)
        return headers, self._sse(p, result, reservation, span)

    async def _sse(
        self,
        p: Prepared,
        result: ChainResult[StreamOpen],
        reservation: Reservation,
        span: Span,
    ) -> AsyncIterator[bytes]:
        stream, item = result.value
        target = result.target
        idle_timeout = self.config.providers[target.provider].timeout_s
        created = int(self._clock())
        chunk_id = f"chatcmpl-{p.request_id}"
        pieces: list[str] = []
        end: StreamEnd | None = None
        interrupted: str | None = None
        error: str | None = None

        def event(payload: dict[str, Any]) -> bytes:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

        def delta(content: dict[str, str], finish: str | None = None) -> bytes:
            return event(
                {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": target.model,
                    "choices": [{"index": 0, "delta": content, "finish_reason": finish}],
                }
            )

        try:
            yield delta({"role": "assistant", "content": ""})
            while True:
                if isinstance(item, StreamEnd):
                    end = item
                    break
                assert isinstance(item, TextDelta)
                if not pieces:
                    self.metrics.ttft.labels(p.team.name, p.route.alias).observe(
                        self._monotonic() - p.started
                    )
                pieces.append(item.text)
                yield delta({"content": item.text})
                try:
                    item = await asyncio.wait_for(anext(stream), idle_timeout)
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    raise ProviderError(
                        ErrorKind.TRANSIENT, f"stream stalled for {idle_timeout:.0f}s"
                    ) from exc
            yield delta({}, end.finish_reason if end else "stop")
            if p.include_usage:
                usage = end.usage if end else Usage()
                yield event(
                    {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": target.model,
                        "choices": [],
                        "usage": _usage_body(usage),
                    }
                )
            yield b"data: [DONE]\n\n"
        except ProviderError as exc:
            # Committed to this target: no fallback, tell the client and stop.
            interrupted = "provider_error"
            error = redact_text(exc.message)
            self.breakers[target.key].record_failure()
            self.metrics.provider_errors.labels(target.provider, target.model, exc.kind.value).inc()
            yield event(
                {
                    "error": {
                        "message": f"stream interrupted: {error}",
                        "type": "api_error",
                        "code": "stream_interrupted",
                    }
                }
            )
        except (asyncio.CancelledError, GeneratorExit):
            interrupted = "client_disconnect"
            raise
        finally:
            await stream.aclose()
            text = "".join(pieces)
            if end is not None:
                usage = end.usage
            else:
                # No usage report from the provider: charge what was delivered.
                usage = Usage(input_tokens=p.prompt_tokens_est, output_tokens=estimate_tokens(text))
            cost = self._settle(p, reservation, target, usage)
            if interrupted:
                self.metrics.stream_interruptions.labels(
                    p.team.name, p.route.alias, interrupted
                ).inc()
                span.set_status(Status(StatusCode.ERROR, interrupted))
            response = ProviderResponse(
                text=text,
                finish_reason=end.finish_reason if end else "interrupted",
                usage=usage,
                model=end.model if end else target.model,
            )
            span.set_attribute("gen_ai.usage.input_tokens", usage.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", usage.output_tokens)
            span.end()
            self._record(
                p,
                status=200
                if interrupted is None
                else (499 if interrupted == "client_disconnect" else 502),
                target=target,
                response=response,
                cost=cost,
                attempts=result.attempts,
                fallbacks=result.fallbacks,
                error=error,
            )

    # -------------------------------------------------------------- output

    def _body(self, p: Prepared, response: ProviderResponse) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{p.request_id}",
            "object": "chat.completion",
            "created": int(self._clock()),
            "model": response.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": response.text},
                    "finish_reason": response.finish_reason,
                }
            ],
            "usage": _usage_body(response.usage),
        }

    def _headers(
        self,
        p: Prepared,
        target: Target,
        response: ProviderResponse | None,
        *,
        attempts: int,
    ) -> dict[str, str]:
        headers = {
            "x-request-id": p.request_id,
            "x-gateway-route": p.route.alias,
            "x-gateway-provider": target.provider,
            "x-gateway-model": response.model if response else target.model,
            "x-gateway-attempts": str(attempts),
            "x-gateway-cache": p.cache_status,
            "x-gateway-budget": self.budgets.state(p.team.name),
        }
        if p.downgraded_from:
            headers["x-gateway-downgraded-from"] = p.downgraded_from
        ignored = list(p.ignored_params)
        if response is not None:
            ignored.extend(response.dropped_params)
        if ignored:
            headers["x-gateway-ignored-params"] = ",".join(sorted(set(ignored)))
        return headers

    def _annotate(self, span: Span, p: Prepared) -> None:
        span.set_attribute("gateway.request_id", p.request_id)
        span.set_attribute("gateway.team", p.team.name)
        span.set_attribute("gateway.route", p.route.alias)
        span.set_attribute("gateway.stream", p.stream)
        span.set_attribute("gateway.cache", p.cache_status)

    def _record(
        self,
        p: Prepared,
        *,
        status: int,
        target: Target | None = None,
        response: ProviderResponse | None = None,
        cost: float = 0.0,
        attempts: int = 0,
        fallbacks: int = 0,
        error: str | None = None,
    ) -> None:
        elapsed = self._monotonic() - p.started
        self.metrics.requests.labels(p.team.name, p.route.alias, str(status), p.cache_status).inc()
        self.metrics.request_latency.labels(
            p.team.name, p.route.alias, str(p.stream).lower()
        ).observe(elapsed)

        event: dict[str, Any] = {
            "request_id": p.request_id,
            "team": p.team.name,
            "requested_model": p.requested_model,
            "route": p.route.alias,
            "downgraded_from": p.downgraded_from,
            "stream": p.stream,
            "status": status,
            "provider": target.provider if target else None,
            "model": response.model if response else (target.model if target else None),
            "attempts": attempts,
            "fallbacks": fallbacks,
            "cache": p.cache_status,
            "latency_ms": round(elapsed * 1000, 1),
            "budget": self.budgets.state(p.team.name),
        }
        if response is not None:
            event.update(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=round(cost, 8),
                finish_reason=response.finish_reason,
            )
        if error:
            event["error"] = error
        if self.config.logging.bodies == "redacted":
            limit = self.config.logging.body_max_chars
            last_user = next((m.content for m in reversed(p.messages) if m.role == "user"), "")
            prompt_counts = redact(last_user)[1]
            for rule, n in prompt_counts.items():
                self.metrics.redactions.labels(rule, "log").inc(n)
            event["prompt_preview"] = preview(last_user, limit)
            if response is not None:
                event["response_preview"] = preview(response.text, limit)
        log_request(event)

    # ------------------------------------------------------------ queries

    def breaker_states(self) -> dict[str, str]:
        return {key: b.state.name.lower() for key, b in self.breakers.items()}


def _usage_body(usage: Usage) -> dict[str, int]:
    prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    return {
        "prompt_tokens": prompt,
        "completion_tokens": usage.output_tokens,
        "total_tokens": prompt + usage.output_tokens,
    }
