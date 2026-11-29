import threading

import pytest

from privacy_router import BreakerState, CircuitBreaker


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(threshold=3, timeout=30.0):
    clock = Clock()
    return CircuitBreaker("b", failure_threshold=threshold, recovery_timeout=timeout, clock=clock), clock


def test_starts_closed_and_allows():
    b, _ = make()
    assert b.state is BreakerState.CLOSED and b.allow()


def test_opens_after_n_consecutive_failures():
    b, _ = make(threshold=3)
    for _ in range(2):
        assert b.allow()
        b.record_failure()
    assert b.state is BreakerState.CLOSED
    assert b.allow()
    b.record_failure()
    assert b.state is BreakerState.OPEN
    assert not b.allow()


def test_success_resets_failure_count():
    b, _ = make(threshold=3)
    b.allow(); b.record_failure()
    b.allow(); b.record_failure()
    b.allow(); b.record_success()
    assert b.consecutive_failures == 0
    b.allow(); b.record_failure()
    assert b.state is BreakerState.CLOSED


def test_open_to_half_open_after_timeout():
    b, clock = make(threshold=1, timeout=30)
    b.allow(); b.record_failure()
    assert b.state is BreakerState.OPEN
    clock.t = 29.9
    assert b.state is BreakerState.OPEN and not b.allow()
    clock.t = 30.0
    assert b.state is BreakerState.HALF_OPEN


def test_half_open_allows_exactly_one_probe():
    b, clock = make(threshold=1, timeout=10)
    b.allow(); b.record_failure()
    clock.t = 10
    assert b.allow() is True      # the probe
    assert b.allow() is False     # everyone else waits
    assert b.allow() is False


def test_probe_success_closes():
    b, clock = make(threshold=1, timeout=10)
    b.allow(); b.record_failure()
    clock.t = 10
    assert b.allow()
    b.record_success()
    assert b.state is BreakerState.CLOSED
    assert b.allow() and b.allow()


def test_probe_failure_reopens_and_restarts_timeout():
    b, clock = make(threshold=1, timeout=10)
    b.allow(); b.record_failure()
    clock.t = 10
    assert b.allow()
    b.record_failure()
    assert b.state is BreakerState.OPEN
    clock.t = 19.9
    assert not b.allow()          # timeout restarted at t=10
    clock.t = 20.0
    assert b.state is BreakerState.HALF_OPEN


def test_release_frees_the_probe_slot_without_counting():
    b, clock = make(threshold=1, timeout=10)
    b.allow(); b.record_failure()
    clock.t = 10
    assert b.allow()
    b.release()
    assert b.state is BreakerState.HALF_OPEN
    assert b.allow()              # a new probe may go


def test_reset():
    b, _ = make(threshold=1)
    b.allow(); b.record_failure()
    b.reset()
    assert b.state is BreakerState.CLOSED and b.allow()


@pytest.mark.parametrize("kwargs", [{"failure_threshold": 0}, {"recovery_timeout": -1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        CircuitBreaker("x", **kwargs)


def test_only_one_thread_wins_the_half_open_probe():
    b, clock = make(threshold=1, timeout=1)
    b.allow(); b.record_failure()
    clock.t = 1
    winners = []
    barrier = threading.Barrier(16)

    def attempt():
        barrier.wait()
        if b.allow():
            winners.append(1)

    threads = [threading.Thread(target=attempt) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(winners) == 1
