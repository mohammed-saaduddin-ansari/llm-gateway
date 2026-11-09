"""Gateway configuration: one YAML file, validated at start-up.

Everything an operator might want to change without a code change lives here:
providers, routes, teams and their budgets, the price table, retry and
circuit-breaker settings, the cache and logging. ``${VAR}`` and
``${VAR:-default}`` are expanded from the environment before parsing, so the
same file works across environments and secrets never have to be written into it.

Validation is strict on purpose. A route that points at an unknown provider,
or a model with no price, is a start-up error rather than a request-time
surprise: a budget cannot be enforced for a model whose cost is unknown.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


ErrorMode = Literal["server_error", "rate_limit", "timeout", "bad_request", "auth"]


class ProviderConfig(_Strict):
    type: Literal["anthropic", "openai", "fake"]
    # Per-attempt timeout. The route deadline still bounds the whole request.
    timeout_s: float = Field(default=60.0, gt=0)
    # anthropic: server-side refusal fallback ("default") for models that support it.
    refusal_fallback: Literal["default", "off"] = "default"
    # openai: any OpenAI-compatible endpoint; the key is read from this env var.
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    # fake: deterministic failure injection for tests and demos.
    fail_with: ErrorMode | None = None
    fail_first: int | None = Field(default=None, ge=0)
    latency_ms: int = Field(default=0, ge=0)


class Price(_Strict):
    """USD per million tokens. Cache prices default to the input price."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    cache_read_per_mtok: float | None = Field(default=None, ge=0)
    cache_write_per_mtok: float | None = Field(default=None, ge=0)


class Target(_Strict):
    provider: str
    model: str

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.model}"


class RouteConfig(_Strict):
    alias: str
    tier: str
    targets: list[Target] = Field(min_length=1)
    max_tokens_default: int = Field(default=1024, ge=1)
    max_tokens_limit: int = Field(default=8192, ge=1)
    # Whole-request deadline across every retry and fallback.
    deadline_s: float = Field(default=60.0, gt=0)
    # anthropic only: output_config.effort. Left unset, the model default applies.
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    # Route used instead when a team past its soft limit has on_soft_limit=downgrade.
    downgrade_to: str | None = None
    cache: bool = True

    @model_validator(mode="after")
    def _limits(self) -> RouteConfig:
        if self.max_tokens_default > self.max_tokens_limit:
            raise ValueError(f"route {self.alias}: max_tokens_default exceeds max_tokens_limit")
        return self

    def fingerprint(self) -> str:
        return ",".join(t.key for t in self.targets)


class BudgetConfig(_Strict):
    period: Literal["daily", "monthly"] = "monthly"
    soft_usd: float | None = Field(default=None, ge=0)
    hard_usd: float | None = Field(default=None, ge=0)
    soft_tokens: int | None = Field(default=None, ge=0)
    hard_tokens: int | None = Field(default=None, ge=0)
    on_soft_limit: Literal["warn", "downgrade"] = "warn"

    @model_validator(mode="after")
    def _soft_below_hard(self) -> BudgetConfig:
        if (
            self.soft_usd is not None
            and self.hard_usd is not None
            and self.soft_usd > self.hard_usd
        ):
            raise ValueError("soft_usd must not exceed hard_usd")
        if (
            self.soft_tokens is not None
            and self.hard_tokens is not None
            and self.soft_tokens > self.hard_tokens
        ):
            raise ValueError("soft_tokens must not exceed hard_tokens")
        return self


class TeamConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,62}$")
    # SHA-256 hex digests of the team's API keys; plaintext keys never live in config.
    api_key_sha256: list[str] = Field(min_length=1)
    allowed_tiers: list[str] = Field(min_length=1)
    budget: BudgetConfig | None = None
    # Mask PII and secrets in prompts before they leave the gateway.
    redact_outbound: bool = False

    @field_validator("api_key_sha256")
    @classmethod
    def _hex_digests(cls, value: list[str]) -> list[str]:
        for digest in value:
            if not _SHA256_HEX.match(digest):
                raise ValueError("api_key_sha256 entries must be 64 lowercase hex characters")
        return value


class BreakerConfig(_Strict):
    failure_threshold: int = Field(default=5, ge=1)
    reset_timeout_s: float = Field(default=30.0, gt=0)


class ResilienceConfig(_Strict):
    max_attempts_per_target: int = Field(default=2, ge=1, le=10)
    backoff_base_s: float = Field(default=0.25, ge=0)
    backoff_cap_s: float = Field(default=4.0, ge=0)
    breaker: BreakerConfig = BreakerConfig()


class CacheConfig(_Strict):
    enabled: bool = True
    ttl_s: float = Field(default=300.0, gt=0)
    max_entries: int = Field(default=1000, ge=1)
    # "team" keeps entries per team; "global" shares them (see README before enabling).
    scope: Literal["team", "global"] = "team"


class LoggingConfig(_Strict):
    # "none": metadata only. "redacted": also a redacted, truncated prompt/response preview.
    bodies: Literal["none", "redacted"] = "redacted"
    body_max_chars: int = Field(default=300, ge=0)


class GatewayConfig(_Strict):
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    pricing: dict[str, dict[str, Price]]
    routes: list[RouteConfig] = Field(min_length=1)
    teams: list[TeamConfig] = Field(min_length=1)
    resilience: ResilienceConfig = ResilienceConfig()
    cache: CacheConfig = CacheConfig()
    logging: LoggingConfig = LoggingConfig()

    @model_validator(mode="after")
    def _cross_references(self) -> GatewayConfig:
        aliases = [r.alias for r in self.routes]
        if len(set(aliases)) != len(aliases):
            raise ValueError("route aliases must be unique")
        for route in self.routes:
            if route.alias.startswith("tier:"):
                raise ValueError(f"route alias {route.alias!r} may not start with 'tier:'")
            for target in route.targets:
                if target.provider not in self.providers:
                    raise ValueError(f"route {route.alias}: unknown provider {target.provider!r}")
                if target.model not in self.pricing.get(target.provider, {}):
                    raise ValueError(
                        f"route {route.alias}: no price for {target.key}; every routable "
                        "model needs a pricing entry so budgets can be enforced"
                    )
            if route.downgrade_to is not None and route.downgrade_to not in aliases:
                raise ValueError(
                    f"route {route.alias}: unknown downgrade_to {route.downgrade_to!r}"
                )

        names = [t.name for t in self.teams]
        if len(set(names)) != len(names):
            raise ValueError("team names must be unique")
        digests = [d for t in self.teams for d in t.api_key_sha256]
        if len(set(digests)) != len(digests):
            raise ValueError("an API key hash is assigned to more than one team")
        return self

    def route(self, alias: str) -> RouteConfig | None:
        return next((r for r in self.routes if r.alias == alias), None)

    def route_for_tier(self, tier: str) -> RouteConfig | None:
        """The first route of a tier, in file order, serves ``model: "tier:<name>"``."""
        return next((r for r in self.routes if r.tier == tier), None)

    def price(self, target: Target) -> Price:
        return self.pricing[target.provider][target.model]


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def expand_env(text: str, env: dict[str, str] | None = None) -> str:
    source = os.environ if env is None else env

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = source.get(name)
        if value is None or value == "":
            if default is None:
                raise ValueError(f"environment variable {name} is not set and has no default")
            return default
        return value

    return _ENV_PATTERN.sub(replace, text)


def parse_config(text: str, env: dict[str, str] | None = None) -> GatewayConfig:
    data: Any = yaml.safe_load(expand_env(text, env))
    if not isinstance(data, dict):
        raise ValueError("config must be a YAML mapping")
    return GatewayConfig.model_validate(data)


def load_config(path: str | Path, env: dict[str, str] | None = None) -> GatewayConfig:
    return parse_config(Path(path).read_text(encoding="utf-8"), env)
