"""Backend interface.

A backend executes a request against one model. It never chooses a route and
knows nothing about sensitivity: the router decides, the pipeline dispatches,
the backend just talks to its provider.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


@dataclass(frozen=True)
class CompletionRequest:
    messages: List[Dict[str, Any]] = field(repr=False)
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompletionResult:
    text: str = field(repr=False)
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: str = "stop"


class Backend(abc.ABC):
    #: provider-side model id, used in the response and the audit log
    model: str

    @abc.abstractmethod
    async def complete(self, request: CompletionRequest) -> CompletionResult:
        """Run the request. Raise ``BackendUnavailable`` for outages /
        overload / auth failures and ``BackendRequestError`` when this
        request itself is rejected."""

    async def aclose(self) -> None:
        """Release network resources. Optional."""
        return None
