"""Provider adapters and the factory that builds them from config."""

from __future__ import annotations

from llm_gateway.config import GatewayConfig, ProviderConfig
from llm_gateway.providers.base import (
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
)
from llm_gateway.providers.fake import FakeProvider

__all__ = [
    "ErrorKind",
    "FakeProvider",
    "Message",
    "Provider",
    "ProviderError",
    "ProviderRequest",
    "ProviderResponse",
    "StreamChunk",
    "StreamEnd",
    "TextDelta",
    "Usage",
    "build_provider",
    "build_providers",
]


def build_provider(name: str, cfg: ProviderConfig) -> Provider:
    if cfg.type == "fake":
        return FakeProvider(
            name, fail_with=cfg.fail_with, fail_first=cfg.fail_first, latency_ms=cfg.latency_ms
        )
    if cfg.type == "anthropic":
        from llm_gateway.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            name, timeout_s=cfg.timeout_s, refusal_fallback=cfg.refusal_fallback
        )
    try:
        from llm_gateway.providers.openai_provider import OpenAIProvider
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError(
            f"provider {name!r} needs the openai extra: pip install 'llm-gateway[openai]'"
        ) from exc
    return OpenAIProvider(
        name, timeout_s=cfg.timeout_s, base_url=cfg.base_url, api_key_env=cfg.api_key_env
    )


def build_providers(config: GatewayConfig) -> dict[str, Provider]:
    return {name: build_provider(name, cfg) for name, cfg in config.providers.items()}
