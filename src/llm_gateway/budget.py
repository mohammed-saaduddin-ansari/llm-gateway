"""Per-team token and cost budgets with soft and hard limits.

Hard limits are enforced with reservations, so concurrent requests cannot
overshoot them:

1. Before calling a provider, the gateway reserves the request's worst case:
   estimated prompt tokens plus ``max_tokens`` of output, priced at the most
   expensive target the route could fall back to.
2. If spent + reserved + this reservation would pass a hard limit, the request
   is refused with 429 before any money is spent.
3. After the call the reservation is replaced by the actual usage the provider
   reported (or released, if nothing was charged).

That is conservative: a request that would have fitted can be refused because
its worst case does not. Callers can lower ``max_tokens`` to fit. The
alternative (check spent < limit, charge afterwards) lets N concurrent
requests each pass the check and overshoot by N times the largest request.

Soft limits never block. Crossing one adds a warning header and, for teams
configured with ``on_soft_limit: downgrade``, moves them to a cheaper route.

State is in process memory: correct for one replica, per-replica for several.
A shared store (Redis with a Lua check-and-reserve, or a database row lock) is
the roadmap item for horizontal scale.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from llm_gateway.config import BudgetConfig, TeamConfig


class BudgetExceeded(Exception):
    def __init__(self, message: str, retry_after_s: int) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after_s = retry_after_s


@dataclass
class _Ledger:
    period: str
    spent_usd: float = 0.0
    spent_tokens: int = 0
    reserved_usd: float = 0.0
    reserved_tokens: int = 0


@dataclass(frozen=True)
class Reservation:
    id: int
    team: str
    period: str
    usd: float
    tokens: int


@dataclass(frozen=True)
class BudgetSnapshot:
    team: str
    period: str
    resets_at: str
    spent_usd: float
    spent_tokens: int
    reserved_usd: float
    reserved_tokens: int
    soft_usd: float | None
    hard_usd: float | None
    soft_tokens: int | None
    hard_tokens: int | None
    state: str  # ok | soft | hard


def _period_key(budget: BudgetConfig | None, now: datetime) -> str:
    if budget is not None and budget.period == "daily":
        return now.strftime("%Y-%m-%d")
    return now.strftime("%Y-%m")


def _period_end(budget: BudgetConfig | None, now: datetime) -> datetime:
    if budget is not None and budget.period == "daily":
        return datetime(now.year, now.month, now.day, tzinfo=UTC) + timedelta(days=1)
    if now.month == 12:
        return datetime(now.year + 1, 1, 1, tzinfo=UTC)
    return datetime(now.year, now.month + 1, 1, tzinfo=UTC)


class BudgetLedger:
    def __init__(self, teams: list[TeamConfig], clock: Callable[[], float] = time.time) -> None:
        self._budgets = {t.name: t.budget for t in teams}
        self._clock = clock
        self._ledgers: dict[str, _Ledger] = {}
        self._ids = itertools.count(1)

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), tz=UTC)

    def _ledger(self, team: str) -> _Ledger:
        period = _period_key(self._budgets.get(team), self._now())
        ledger = self._ledgers.get(team)
        if ledger is None or ledger.period != period:
            ledger = _Ledger(period=period)
            self._ledgers[team] = ledger
        return ledger

    def seconds_until_reset(self, team: str) -> int:
        now = self._now()
        return max(1, int((_period_end(self._budgets.get(team), now) - now).total_seconds()))

    def state(self, team: str) -> str:
        budget = self._budgets.get(team)
        if budget is None:
            return "ok"
        ledger = self._ledger(team)
        if (budget.hard_usd is not None and ledger.spent_usd >= budget.hard_usd) or (
            budget.hard_tokens is not None and ledger.spent_tokens >= budget.hard_tokens
        ):
            return "hard"
        if (budget.soft_usd is not None and ledger.spent_usd >= budget.soft_usd) or (
            budget.soft_tokens is not None and ledger.spent_tokens >= budget.soft_tokens
        ):
            return "soft"
        return "ok"

    def check_hard(self, team: str) -> None:
        if self.state(team) == "hard":
            raise BudgetExceeded(
                f"team {team} has reached its hard budget for this period",
                self.seconds_until_reset(team),
            )

    def fits(self, team: str, usd: float, tokens: int) -> bool:
        """Would a reservation of this size succeed right now? (No side effects.)"""
        budget = self._budgets.get(team)
        if budget is None:
            return True
        ledger = self._ledger(team)
        if budget.hard_usd is not None and (
            ledger.spent_usd + ledger.reserved_usd + usd > budget.hard_usd
        ):
            return False
        return budget.hard_tokens is None or (
            ledger.spent_tokens + ledger.reserved_tokens + tokens <= budget.hard_tokens
        )

    def reserve(self, team: str, usd: float, tokens: int) -> Reservation:
        budget = self._budgets.get(team)
        ledger = self._ledger(team)
        if budget is not None:
            if budget.hard_usd is not None:
                committed = ledger.spent_usd + ledger.reserved_usd
                if committed + usd > budget.hard_usd:
                    raise BudgetExceeded(
                        f"request could cost up to ${usd:.6f}; team {team} has "
                        f"${max(0.0, budget.hard_usd - committed):.6f} left this period "
                        "(lower max_tokens to fit)",
                        self.seconds_until_reset(team),
                    )
            if budget.hard_tokens is not None:
                committed_t = ledger.spent_tokens + ledger.reserved_tokens
                if committed_t + tokens > budget.hard_tokens:
                    raise BudgetExceeded(
                        f"request could use up to {tokens} tokens; team {team} has "
                        f"{max(0, budget.hard_tokens - committed_t)} left this period "
                        "(lower max_tokens to fit)",
                        self.seconds_until_reset(team),
                    )
        ledger.reserved_usd += usd
        ledger.reserved_tokens += tokens
        return Reservation(next(self._ids), team, ledger.period, usd, tokens)

    def release(self, reservation: Reservation) -> None:
        ledger = self._ledger(reservation.team)
        if ledger.period == reservation.period:
            ledger.reserved_usd = max(0.0, ledger.reserved_usd - reservation.usd)
            ledger.reserved_tokens = max(0, ledger.reserved_tokens - reservation.tokens)

    def settle(self, reservation: Reservation, usd: float, tokens: int) -> None:
        """Swap a reservation for actual spend. Spend lands in the current period."""
        self.release(reservation)
        ledger = self._ledger(reservation.team)
        ledger.spent_usd += usd
        ledger.spent_tokens += tokens

    def snapshot(self, team: str) -> BudgetSnapshot:
        budget = self._budgets.get(team)
        ledger = self._ledger(team)
        now = self._now()
        return BudgetSnapshot(
            team=team,
            period=ledger.period,
            resets_at=_period_end(budget, now).isoformat(),
            spent_usd=round(ledger.spent_usd, 6),
            spent_tokens=ledger.spent_tokens,
            reserved_usd=round(ledger.reserved_usd, 6),
            reserved_tokens=ledger.reserved_tokens,
            soft_usd=budget.soft_usd if budget else None,
            hard_usd=budget.hard_usd if budget else None,
            soft_tokens=budget.soft_tokens if budget else None,
            hard_tokens=budget.hard_tokens if budget else None,
            state=self.state(team),
        )
