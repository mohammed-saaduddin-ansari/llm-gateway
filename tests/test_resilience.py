import random

from llm_gateway.resilience import BreakerState, CircuitBreaker, backoff_delay


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_breaker_opens_after_consecutive_failures_and_recovers_via_probe() -> None:
    clock = Clock()
    changes: list[BreakerState] = []
    b = CircuitBreaker(
        failure_threshold=3, reset_timeout_s=10, clock=clock, on_change=changes.append
    )
    for _ in range(2):
        b.record_failure()
    assert b.allow()
    b.record_failure()
    assert b.state is BreakerState.OPEN
    assert not b.allow()

    clock.t = 10.0
    assert b.allow()  # the single half-open probe
    assert b.state is BreakerState.HALF_OPEN
    assert not b.allow()  # second caller is refused while the probe is out
    b.record_success()
    assert b.state is BreakerState.CLOSED
    assert changes == [BreakerState.OPEN, BreakerState.HALF_OPEN, BreakerState.CLOSED]


def test_success_resets_the_consecutive_count() -> None:
    b = CircuitBreaker(failure_threshold=2, reset_timeout_s=10, clock=Clock())
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state is BreakerState.CLOSED


def test_failed_probe_reopens() -> None:
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, reset_timeout_s=5, clock=clock)
    b.record_failure()
    clock.t = 5
    assert b.allow()
    b.record_failure()
    assert b.state is BreakerState.OPEN
    clock.t = 9
    assert not b.allow()


def test_lost_probe_expires() -> None:
    clock = Clock()
    b = CircuitBreaker(failure_threshold=1, reset_timeout_s=5, clock=clock)
    b.record_failure()
    clock.t = 5
    assert b.allow()  # probe taken, caller never reports back
    clock.t = 9
    assert not b.allow()
    clock.t = 10
    assert b.allow()


def test_backoff_is_full_jitter_and_capped() -> None:
    rng = random.Random(7)
    delays = [backoff_delay(a, base_s=1, cap_s=4, rng=rng) for a in range(6) for _ in range(50)]
    assert all(0 <= d <= 4 for d in delays)
    assert max(delays) > 3  # the cap is reachable
    assert len({round(d, 6) for d in delays}) > 100  # actually jittered


def test_retry_after_is_a_floor() -> None:
    d = backoff_delay(0, base_s=0.1, cap_s=1, rng=random.Random(1), retry_after_s=0.8)
    assert d >= 0.8
