"""Exception types.

Messages in this module are deliberately generic. Exceptions must never embed
prompt text, upstream response bodies, or matched spans, because tracebacks
end up in logs.
"""

from __future__ import annotations


class PrivacyRouterError(Exception):
    """Base class for all router errors."""


class InvalidRequestError(PrivacyRouterError, ValueError):
    """The request is malformed (bad roles, empty messages, wrong types)."""


class InputTooLargeError(InvalidRequestError):
    """The combined request text exceeds the configured limit."""


class LocalBackendUnavailable(PrivacyRouterError):
    """A request that must stay local could not be served locally.

    This is a hard stop. The router never falls back to a cloud backend for
    a sensitive request.
    """


class NoBackendAvailable(PrivacyRouterError):
    """Every allowed route for a clean request is down or has an open breaker."""


class BackendError(PrivacyRouterError):
    """Base class for errors raised by a backend."""


class BackendUnavailable(BackendError):
    """The backend is down, overloaded, rejecting credentials, or returned
    garbage. Counts against the circuit breaker; a clean request may fall back
    to another route."""


class BackendRequestError(BackendError):
    """The backend rejected this particular request (bad parameters, etc).

    Does not count against the circuit breaker and does not trigger fallback,
    because another backend would most likely reject it too.
    """
