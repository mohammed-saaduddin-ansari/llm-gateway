"""Cost from the configured price table. No prices live in code."""

from __future__ import annotations

from llm_gateway.config import GatewayConfig, Price, RouteConfig
from llm_gateway.providers.base import Usage

_MTOK = 1_000_000


def cost_usd(price: Price, usage: Usage) -> float:
    cache_read = price.cache_read_per_mtok
    cache_write = price.cache_write_per_mtok
    return (
        usage.input_tokens * price.input_per_mtok
        + usage.output_tokens * price.output_per_mtok
        + usage.cache_read_tokens * (price.input_per_mtok if cache_read is None else cache_read)
        + usage.cache_write_tokens * (price.input_per_mtok if cache_write is None else cache_write)
    ) / _MTOK


def worst_case_usd(
    config: GatewayConfig, route: RouteConfig, prompt_tokens: int, max_tokens: int
) -> float:
    """The most this request could cost on any target the route might fall back to."""
    return max(
        cost_usd(config.price(t), Usage(input_tokens=prompt_tokens, output_tokens=max_tokens))
        for t in route.targets
    )
