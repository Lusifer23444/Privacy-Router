"""In-memory backend for offline tests, demos and the eval harness.

This is a test double: it records every request it receives in ``calls`` so a
test can assert that a cloud backend was never contacted for a sensitive
request.
"""

from __future__ import annotations

import asyncio
from typing import Callable, List, Optional, Type

from ..errors import BackendError, BackendUnavailable
from ..messages import estimate_tokens, message_text
from .base import Backend, CompletionRequest, CompletionResult


class FakeBackend(Backend):
    def __init__(
        self,
        model: str,
        *,
        latency_s: float = 0.0,
        responder: Optional[Callable[[CompletionRequest], str]] = None,
        fail_with: Optional[Type[BackendError]] = None,
    ) -> None:
        self.model = model
        self.calls: List[CompletionRequest] = []
        self._latency_s = latency_s
        self._responder = responder
        self._fail_with: Optional[Type[BackendError]] = fail_with
        self._fail_remaining: Optional[int] = None  # None = fail forever while _fail_with set

    # -- failure injection ------------------------------------------------- #

    def set_failing(self, exc_type: Optional[Type[BackendError]] = BackendUnavailable) -> None:
        """Fail every call until ``set_failing(None)``."""
        self._fail_with = exc_type
        self._fail_remaining = None

    def fail_next(self, n: int, exc_type: Type[BackendError] = BackendUnavailable) -> None:
        """Fail the next ``n`` calls, then recover."""
        self._fail_with = exc_type
        self._fail_remaining = n

    # -- Backend ------------------------------------------------------------ #

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        self.calls.append(request)
        if self._latency_s:
            await asyncio.sleep(self._latency_s)
        if self._fail_with is not None:
            exc_type = self._fail_with
            if self._fail_remaining is not None:
                self._fail_remaining -= 1
                if self._fail_remaining <= 0:
                    self._fail_with = None
                    self._fail_remaining = None
            raise exc_type("fake backend failure")

        if self._responder is not None:
            text = self._responder(request)
        else:
            text = f"[fake:{self.model}] ok"
        prompt_tokens = sum(estimate_tokens(message_text(m)) for m in request.messages)
        return CompletionResult(
            text=text,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=estimate_tokens(text),
        )
