"""OpenTelemetry tracing.

Spans are always created. They are exported over OTLP/HTTP only when the
standard ``OTEL_EXPORTER_OTLP_ENDPOINT`` variable is set, so local runs and
CI need no collector. Spans carry metadata only (team, route, provider,
model, token counts, outcome), never prompt or response text.

Attribute names for model and usage follow the OpenTelemetry GenAI semantic
conventions (``gen_ai.request.model``, ``gen_ai.usage.input_tokens`` ...);
gateway-specific ones use a ``gateway.`` prefix.
"""

from __future__ import annotations

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter

_configured = False


def setup_tracing(exporter: SpanExporter | None = None) -> None:
    """Install a global tracer provider once per process."""
    global _configured
    if _configured:
        return
    provider = TracerProvider(
        resource=Resource.create(
            {"service.name": os.environ.get("OTEL_SERVICE_NAME", "llm-gateway")}
        )
    )
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _configured = True


tracer = trace.get_tracer("llm_gateway")
