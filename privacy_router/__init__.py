"""privacy-router: route AI requests by sensitivity and complexity.

Sensitive -> LOCAL (never leaves the machine). Clean and simple -> CLOUD_CHEAP.
Clean and complex -> CLOUD_STRONG. Fail closed everywhere.
"""

__version__ = "0.1.0"

from .audit import AuditLogger, AuditRecord, JsonlFileSink, LoggingSink, MemorySink
from .backends import Backend, CloudKeyswapBackend, FakeBackend, OllamaBackend
from .breaker import BreakerState, CircuitBreaker
from .client import ChatResult, Plan, PrivacyRouter
from .config import ModelRegistry, ModelSpec, Settings
from .detect import RuleDetector, default_detectors, scan_segments
from .errors import (
    BackendError,
    BackendRequestError,
    BackendUnavailable,
    InputTooLargeError,
    InvalidRequestError,
    LocalBackendUnavailable,
    NoBackendAvailable,
    PrivacyRouterError,
)
from .messages import Attachment
from .router import RouterPolicy, decide, score_complexity
from .types import Category, Complexity, Decision, Finding, Route, Segment, SegmentKind

__all__ = [
    "__version__",
    "Attachment",
    "AuditLogger",
    "AuditRecord",
    "Backend",
    "BackendError",
    "BackendRequestError",
    "BackendUnavailable",
    "BreakerState",
    "Category",
    "ChatResult",
    "CircuitBreaker",
    "CloudKeyswapBackend",
    "Complexity",
    "Decision",
    "FakeBackend",
    "Finding",
    "InputTooLargeError",
    "InvalidRequestError",
    "JsonlFileSink",
    "LocalBackendUnavailable",
    "LoggingSink",
    "MemorySink",
    "ModelRegistry",
    "ModelSpec",
    "NoBackendAvailable",
    "OllamaBackend",
    "Plan",
    "PrivacyRouter",
    "PrivacyRouterError",
    "Route",
    "RouterPolicy",
    "RuleDetector",
    "Segment",
    "SegmentKind",
    "Settings",
    "decide",
    "default_detectors",
    "scan_segments",
    "score_complexity",
]
