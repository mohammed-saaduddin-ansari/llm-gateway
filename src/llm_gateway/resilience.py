"""Circuit breaker and jittered backoff.

One breaker per target (provider + model), shared by every route that uses
it, because a breaker describes the health of an upstream, not of a route.

The breaker counts consecutive failures. That is deliberately simple: it
reacts within ``failure_threshold`` calls of an outage and needs no window
bookkeeping. A failure-rate breaker over a sliding window would be kinder to
a target that fails 1 call in 10, at the cost of more state; see the README.

States:
  closed     every call allowed; ``failure_threshold`` consecutive failures -> open
  open       calls refused until ``reset_timeout_s`` has passed -> half_open
  half_open  one probe allowed; success -> closed, failure -> open
A probe that never reports back (its caller was cancelled) expires after
``reset_timeout_s`` so the breaker cannot wedge in half_open.
"""

from __future__ import annotations

import enum
import random
import time
from collections.abc import Callable


class BreakerState(enum.IntEnum):
    # Integer values are exported as a Prometheus gauge.
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


class CircuitBreaker:
    def __init__(
        self,
        *,
        failure_threshold: int,
        reset_timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[BreakerState], None] | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._clock = clock
        self._on_change = on_change
        self.state = BreakerState.CLOSED
        self.failures = 0
        self._opened_at = 0.0
        self._probe_started: float | None = None

    def _set(self, state: BreakerState) -> None:
        if state is not self.state:
            self.state = state
            if self._on_change:
                self._on_change(state)

    def allow(self) -> bool:
        now = self._clock()
        if self.state is BreakerState.CLOSED:
            return True
        if self.state is BreakerState.OPEN:
            if now - self._opened_at < self.reset_timeout_s:
                return False
            self._set(BreakerState.HALF_OPEN)
            self._probe_started = now
            return True
        # HALF_OPEN: one probe at a time, unless the last one went missing.
        if self._probe_started is not None and now - self._probe_started < self.reset_timeout_s:
            return False
        self._probe_started = now
        return True

    def record_success(self) -> None:
        self.failures = 0
        self._probe_started = None
        self._set(BreakerState.CLOSED)

    def record_failure(self) -> None:
        self._probe_started = None
        if self.state is BreakerState.HALF_OPEN:
            self._opened_at = self._clock()
            self._set(BreakerState.OPEN)
            return
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self._opened_at = self._clock()
            self._set(BreakerState.OPEN)


def backoff_delay(
    attempt: int,
    *,
    base_s: float,
    cap_s: float,
    rng: random.Random,
    retry_after_s: float | None = None,
) -> float:
    """Full-jitter exponential backoff: uniform(0, min(cap, base * 2**attempt)).

    Full jitter spreads retries from many clients across the window instead of
    synchronising them into waves. A provider's Retry-After is honoured as a
    floor when it fits under the cap; a longer one is the caller's signal to
    stop retrying this target and fall back instead.
    """
    ceiling = min(cap_s, base_s * (2**attempt))
    delay = rng.uniform(0, ceiling)
    if retry_after_s is not None:
        delay = max(delay, retry_after_s)
    return delay
