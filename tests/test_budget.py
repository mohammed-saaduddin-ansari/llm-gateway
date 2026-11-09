from datetime import UTC, datetime

import pytest

from llm_gateway.budget import BudgetExceeded, BudgetLedger
from llm_gateway.config import BudgetConfig, TeamConfig, hash_key


def team(name: str, budget: BudgetConfig | None) -> TeamConfig:
    return TeamConfig(
        name=name, api_key_sha256=[hash_key(name)], allowed_tiers=["economy"], budget=budget
    )


class Clock:
    def __init__(self, when: datetime) -> None:
        self.t = when.timestamp()

    def __call__(self) -> float:
        return self.t


def test_reservation_blocks_concurrent_overshoot() -> None:
    ledger = BudgetLedger([team("t", BudgetConfig(hard_usd=1.0))])
    ledger.reserve("t", 0.6, 10)
    # Spent is still 0, but the in-flight reservation counts.
    with pytest.raises(BudgetExceeded, match="lower max_tokens"):
        ledger.reserve("t", 0.6, 10)


def test_settle_replaces_reservation_with_actual() -> None:
    ledger = BudgetLedger([team("t", BudgetConfig(soft_usd=0.1, hard_usd=1.0))])
    r = ledger.reserve("t", 0.9, 1000)
    ledger.settle(r, 0.2, 50)
    snap = ledger.snapshot("t")
    assert snap.spent_usd == pytest.approx(0.2)
    assert snap.reserved_usd == 0
    assert snap.spent_tokens == 50
    assert snap.state == "soft"


def test_release_frees_the_reservation() -> None:
    ledger = BudgetLedger([team("t", BudgetConfig(hard_usd=1.0))])
    r = ledger.reserve("t", 0.9, 1)
    ledger.release(r)
    ledger.reserve("t", 0.9, 1)


def test_hard_state_and_token_limit() -> None:
    ledger = BudgetLedger([team("t", BudgetConfig(hard_tokens=100))])
    r = ledger.reserve("t", 0, 100)
    ledger.settle(r, 0, 100)
    assert ledger.state("t") == "hard"
    with pytest.raises(BudgetExceeded):
        ledger.check_hard("t")


def test_daily_period_rolls_over_at_utc_midnight() -> None:
    clock = Clock(datetime(2026, 11, 9, 23, 59, tzinfo=UTC))
    ledger = BudgetLedger([team("t", BudgetConfig(period="daily", hard_usd=1.0))], clock=clock)
    ledger.settle(ledger.reserve("t", 1.0, 0), 1.0, 0)
    assert ledger.state("t") == "hard"
    assert ledger.seconds_until_reset("t") == 60
    clock.t = datetime(2026, 11, 10, 0, 0, 1, tzinfo=UTC).timestamp()
    assert ledger.state("t") == "ok"
    assert ledger.snapshot("t").period == "2026-11-10"


def test_monthly_reset_handles_december() -> None:
    clock = Clock(datetime(2026, 12, 31, 12, tzinfo=UTC))
    ledger = BudgetLedger([team("t", BudgetConfig())], clock=clock)
    assert ledger.snapshot("t").resets_at.startswith("2027-01-01")


def test_team_without_budget_is_tracked_but_unlimited() -> None:
    ledger = BudgetLedger([team("t", None)])
    r = ledger.reserve("t", 1e6, 10**9)
    ledger.settle(r, 5.0, 10)
    assert ledger.snapshot("t").spent_usd == 5.0
    assert ledger.state("t") == "ok"
