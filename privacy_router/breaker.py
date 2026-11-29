"""Per-backend circuit breaker.

    CLOSED --(N consecutive failures)--> OPEN
    OPEN   --(recovery timeout)--------> HALF_OPEN   (exactly one probe allowed)
    HALF_OPEN --(probe succeeds)-------> CLOSED
    HALF_OPEN --(probe fails)-----------> OPEN       (timeout restarts)

Usage: call ``allow()`` before a request. If it returns True you now own the
outcome and must call exactly one of ``record_success()``,
``record_failure()`` or ``release()`` (request rejected for reasons unrelated
to backend health, or cancelled).
"""

from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Callable


class BreakerState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout < 0:
            raise ValueError("recovery_timeout must be >= 0")
        self.name = name
        self._threshold = failure_threshold
        self._timeout = recovery_timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False

    # -- introspection ----------------------------------------------------- #

    @property
    def state(self) -> BreakerState:
        with self._lock:
            self._maybe_half_open()
            return self._state

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._failures

    # -- protocol ----------------------------------------------------------- #

    def allow(self) -> bool:
        """May a request go to this backend right now?"""
        with self._lock:
            self._maybe_half_open()
            if self._state is BreakerState.CLOSED:
                return True
            if self._state is BreakerState.HALF_OPEN and not self._probe_in_flight:
                self._probe_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._probe_in_flight = False
            self._state = BreakerState.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self._probe_in_flight = False
            if self._state is BreakerState.HALF_OPEN:
                self._trip()
                return
            self._failures += 1
            if self._failures >= self._threshold:
                self._trip()

    def release(self) -> None:
        """Give back a permission from ``allow()`` without counting an outcome."""
        with self._lock:
            self._probe_in_flight = False

    def reset(self) -> None:
        with self._lock:
            self._state = BreakerState.CLOSED
            self._failures = 0
            self._probe_in_flight = False

    # -- internals (lock held) ---------------------------------------------- #

    def _trip(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock()

    def _maybe_half_open(self) -> None:
        if self._state is BreakerState.OPEN and self._clock() - self._opened_at >= self._timeout:
            self._state = BreakerState.HALF_OPEN
            self._probe_in_flight = False
