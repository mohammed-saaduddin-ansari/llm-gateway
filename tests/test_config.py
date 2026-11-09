from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_gateway.config import expand_env, hash_key, load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]
DIGEST = hash_key("k")

BASE = f"""
providers:
  p: {{type: fake}}
pricing:
  p:
    m: {{input_per_mtok: 1, output_per_mtok: 2}}
routes:
  - alias: chat
    tier: economy
    targets: [{{provider: p, model: m}}]
teams:
  - name: t
    api_key_sha256: ["{DIGEST}"]
    allowed_tiers: [economy]
"""


def test_shipped_configs_validate() -> None:
    fake = load_config(ROOT / "config" / "gateway.fake.yaml")
    assert {r.alias for r in fake.routes} == {"chat-economy", "chat-standard", "chat-flaky"}
    example = load_config(
        ROOT / "config" / "gateway.example.yaml",
        env={"TEAM_SEARCH_KEY_SHA256": hash_key("a"), "TEAM_RESEARCH_KEY_SHA256": hash_key("b")},
    )
    premium = example.route("chat-premium")
    assert premium is not None
    assert premium.targets[0].model == "claude-opus-5-5"


def test_env_expansion_with_default_and_override() -> None:
    assert expand_env("${A:-x}-${B}", env={"B": "y"}) == "x-y"
    assert expand_env("${A:-x}", env={"A": "z"}) == "z"
    with pytest.raises(ValueError, match="MISSING"):
        expand_env("${MISSING}", env={})


def test_unpriced_model_is_a_startup_error() -> None:
    bad = BASE.replace("m: {input_per_mtok", "other: {input_per_mtok")
    with pytest.raises(ValidationError, match="no price for p/m"):
        parse_config(bad, env={})


def test_unknown_provider_rejected() -> None:
    bad = BASE.replace("{provider: p, model: m}", "{provider: nope, model: m}")
    with pytest.raises(ValidationError, match="unknown provider"):
        parse_config(bad, env={})


def test_key_hash_must_be_hex_digest() -> None:
    with pytest.raises(ValidationError, match="64 lowercase hex"):
        parse_config(BASE.replace(DIGEST, "plaintext-key"), env={})


def test_soft_limit_above_hard_rejected() -> None:
    bad = BASE + "    budget: {soft_usd: 5, hard_usd: 1}\n"
    with pytest.raises(ValidationError, match="soft_usd"):
        parse_config(bad, env={})


def test_tier_lookup_uses_first_route_in_file_order() -> None:
    cfg = parse_config(BASE, env={})
    route = cfg.route_for_tier("economy")
    assert route is not None
    assert route.alias == "chat"
    assert cfg.route_for_tier("premium") is None
