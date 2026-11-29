import asyncio
from typing import Dict

import pytest

from privacy_router import (
    AuditLogger,
    CircuitBreaker,
    FakeBackend,
    MemorySink,
    PrivacyRouter,
    Route,
)
from privacy_router.config import ModelRegistry


def run(coro):
    """Run a coroutine to completion (no pytest-asyncio dependency)."""
    return asyncio.run(coro)


class Rig:
    """A PrivacyRouter wired to fake backends with inspectable pieces."""

    def __init__(self, **router_kwargs):
        self.registry = ModelRegistry.default()
        self.backends: Dict[Route, FakeBackend] = {
            r: FakeBackend(self.registry.spec(r).id) for r in Route
        }
        self.sink = MemorySink()
        self.clock = [0.0]
        self.breakers = {
            r: CircuitBreaker(r.value, failure_threshold=2, recovery_timeout=10, clock=lambda: self.clock[0])
            for r in Route
        }
        self.router = PrivacyRouter(
            self.backends,
            registry=self.registry,
            audit=AuditLogger([self.sink]),
            breakers=self.breakers,
            **router_kwargs,
        )

    @property
    def local(self) -> FakeBackend:
        return self.backends[Route.LOCAL]

    @property
    def cheap(self) -> FakeBackend:
        return self.backends[Route.CLOUD_CHEAP]

    @property
    def strong(self) -> FakeBackend:
        return self.backends[Route.CLOUD_STRONG]

    def chat(self, text, **kwargs):
        return run(self.router.chat([{"role": "user", "content": text}], **kwargs))


@pytest.fixture
def rig():
    return Rig()
