"""Zero-prompt audit logging.

An audit record is built from a fixed allowlist of fields. Every string is
validated against a strict pattern (reason codes are ``[A-Z0-9_]``, model ids
are a conservative identifier charset) and replaced with ``INVALID`` if it
does not match, so even a coding mistake cannot smuggle free text - and
therefore prompt text - into the log. Prompts, responses, matched spans and
exception messages are never accepted by this module.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Iterable, List, Optional, Protocol, Sequence, Tuple

_CODE_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/\-]{1,100}$")
_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")
INVALID = "INVALID"

AUDIT_FIELDS: Tuple[str, ...] = (
    "ts",
    "request_id",
    "route",
    "model",
    "outcome",
    "reasons",
    "attempted_routes",
    "fallback_used",
    "prompt_tokens",
    "completion_tokens",
    "usage_estimated",
    "latency_ms",
    "detector_ms",
    "cost_usd",
    "segment_count",
    "finding_count",
)


def _code(value: object) -> str:
    return value if isinstance(value, str) and _CODE_RE.match(value) else INVALID


def _model(value: object) -> str:
    return value if isinstance(value, str) and _MODEL_RE.match(value) else INVALID


def _int(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _float(value: object, digits: int = 3) -> float:
    return round(float(value), digits) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


@dataclass(frozen=True)
class AuditRecord:
    ts: str
    request_id: str
    route: str
    model: str
    outcome: str
    reasons: Tuple[str, ...]
    attempted_routes: Tuple[str, ...]
    fallback_used: bool
    prompt_tokens: int
    completion_tokens: int
    usage_estimated: bool
    latency_ms: float
    detector_ms: float
    cost_usd: float
    segment_count: int
    finding_count: int

    @classmethod
    def build(
        cls,
        *,
        request_id: str,
        route: str,
        model: str,
        outcome: str,
        reasons: Iterable[str],
        attempted_routes: Iterable[str] = (),
        fallback_used: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        usage_estimated: bool = False,
        latency_ms: float = 0.0,
        detector_ms: float = 0.0,
        cost_usd: float = 0.0,
        segment_count: int = 0,
        finding_count: int = 0,
        ts: Optional[str] = None,
    ) -> "AuditRecord":
        return cls(
            ts=ts or datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            request_id=request_id if isinstance(request_id, str) and _ID_RE.match(request_id) else INVALID,
            route=_code(route),
            model=_model(model),
            outcome=_code(outcome),
            reasons=tuple(_code(r) for r in reasons),
            attempted_routes=tuple(_code(r) for r in attempted_routes),
            fallback_used=bool(fallback_used),
            prompt_tokens=_int(prompt_tokens),
            completion_tokens=_int(completion_tokens),
            usage_estimated=bool(usage_estimated),
            latency_ms=_float(latency_ms),
            detector_ms=_float(detector_ms),
            cost_usd=_float(cost_usd, 8),
            segment_count=_int(segment_count),
            finding_count=_int(finding_count),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        data["attempted_routes"] = list(self.attempted_routes)
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)


class AuditSink(Protocol):
    def write(self, line: str) -> None: ...


class MemorySink:
    """Collects audit lines in memory (tests, notebooks)."""

    def __init__(self) -> None:
        self.lines: List[str] = []

    def write(self, line: str) -> None:
        self.lines.append(line)

    def records(self) -> List[dict]:
        return [json.loads(line) for line in self.lines]


class JsonlFileSink:
    """Appends one JSON object per line. Thread-safe."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()

    def write(self, line: str) -> None:
        with self._lock:
            with open(self._path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


class LoggingSink:
    """Emits audit lines through the stdlib logging module."""

    def __init__(self, logger_name: str = "privacy_router.audit", level: int = logging.INFO) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level

    def write(self, line: str) -> None:
        self._logger.log(self._level, "%s", line)


class AuditLogger:
    def __init__(self, sinks: Optional[Sequence[AuditSink]] = None) -> None:
        self._sinks: Tuple[AuditSink, ...] = tuple(sinks) if sinks is not None else (LoggingSink(),)
        self.emit_failures = 0

    def emit(self, record: AuditRecord) -> None:
        line = record.to_json()
        for sink in self._sinks:
            try:
                sink.write(line)
            except Exception:
                # A broken sink must not take the request path down, and its
                # exception text is not logged (it could echo the line).
                self.emit_failures += 1
