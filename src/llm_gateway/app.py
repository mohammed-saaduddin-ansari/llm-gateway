"""FastAPI application: an OpenAI-style HTTP surface over ``Gateway``.

Endpoints
  POST /v1/chat/completions   chat completions, streaming or not
  GET  /v1/models             route aliases the caller's team may use
  GET  /v1/usage              the caller's budget for the current period
  GET  /healthz               liveness
  GET  /readyz                readiness plus circuit-breaker states
  GET  /metrics               Prometheus exposition

/metrics is unauthenticated, like most exporters: serve it on an internal
network only, or put it behind the ingress's auth.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError

from llm_gateway import __version__
from llm_gateway.config import GatewayConfig, load_config
from llm_gateway.gateway import Gateway, GatewayError
from llm_gateway.request_log import configure_logging
from llm_gateway.schemas import ChatCompletionRequest
from llm_gateway.telemetry import setup_tracing

DEFAULT_CONFIG = "config/gateway.fake.yaml"


def create_app(gateway: Gateway) -> FastAPI:
    app = FastAPI(title="llm-gateway", version=__version__)
    app.state.gateway = gateway

    @app.exception_handler(GatewayError)
    async def gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        message = (
            f"{location}: {first.get('msg', 'invalid request')}" if location else "invalid request"
        )
        return JSONResponse(GatewayError(400, "invalid_request", message).body(), status_code=400)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        authorization: Annotated[str | None, Header()] = None,
        x_gateway_cache: Annotated[str | None, Header()] = None,
    ) -> Response:
        # Authenticate before parsing, so an unauthenticated caller learns nothing
        # about the request schema and cannot make the gateway do any work.
        team = gateway.authenticate(authorization)
        try:
            body = ChatCompletionRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            raise GatewayError(400, "invalid_request", _first_error(exc.errors())) from exc
        prepared = gateway.prepare(team, body, x_gateway_cache)
        if prepared.stream:
            headers, events = await gateway.open_stream(prepared)
            headers["cache-control"] = "no-cache"
            return StreamingResponse(events, media_type="text/event-stream", headers=headers)
        completion = await gateway.complete(prepared)
        return JSONResponse(completion.body, headers=completion.headers)

    @app.get("/v1/models")
    async def models(authorization: Annotated[str | None, Header()] = None) -> dict[str, object]:
        team = gateway.authenticate(authorization)
        return {
            "object": "list",
            "data": [
                {"id": r.alias, "object": "model", "owned_by": "llm-gateway", "tier": r.tier}
                for r in gateway.allowed_routes(team)
            ],
        }

    @app.get("/v1/usage")
    async def usage(authorization: Annotated[str | None, Header()] = None) -> dict[str, object]:
        team = gateway.authenticate(authorization)
        return asdict(gateway.budgets.snapshot(team.name))

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, object]:
        return {"status": "ready", "circuits": gateway.breaker_states()}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(gateway.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


def _first_error(errors: Sequence[Any]) -> str:
    if not errors:
        return "invalid request"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    message = str(first.get("msg", "invalid request"))
    return f"{location}: {message}" if location else message


def build_gateway(config: GatewayConfig | None = None) -> Gateway:
    return Gateway(config or load_config(os.environ.get("GATEWAY_CONFIG", DEFAULT_CONFIG)))


def app_from_env() -> FastAPI:
    """Uvicorn factory: ``uvicorn llm_gateway.app:app_from_env --factory``."""
    configure_logging()
    setup_tracing()
    return create_app(build_gateway())
