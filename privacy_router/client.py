"""The pipeline: scan -> score -> decide -> dispatch -> audit.

This is the only module that wires the pure pieces (detectors, router) to the
effectful ones (backends, breakers, audit log). The rules it enforces:

* A sensitive decision has exactly one candidate route, LOCAL. If LOCAL is
  down or its breaker is open the request fails with ``LocalBackendUnavailable``.
  No cloud backend is ever contacted for it.
* A clean decision may fall back across cloud routes when a breaker is open or
  a backend is unavailable.
* Exactly one audit record is written per request, success or failure, and it
  contains no prompt text.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .audit import AuditLogger, AuditRecord, JsonlFileSink, LoggingSink
from .backends import (
    Backend,
    CloudKeyswapBackend,
    CompletionRequest,
    CompletionResult,
    FakeBackend,
    OllamaBackend,
)
from .breaker import CircuitBreaker
from .config import ModelRegistry, Settings
from .detect import Detector, default_detectors, scan_segments
from .errors import (
    BackendRequestError,
    BackendUnavailable,
    InputTooLargeError,
    InvalidRequestError,
    LocalBackendUnavailable,
    NoBackendAvailable,
)
from .messages import (
    AttachmentLike,
    build_outgoing,
    build_segments,
    estimate_tokens,
    message_text,
    total_text_chars,
)
from .router import DEFAULT_POLICY, RouterPolicy, decide, score_complexity
from .types import Complexity, Decision, Finding, Route, Segment

_PASSTHROUGH_PARAMS = (
    "temperature",
    "top_p",
    "max_tokens",
    "stop",
    "seed",
    "frequency_penalty",
    "presence_penalty",
)


#: inputs larger than this are scanned in a worker thread
_THREAD_SCAN_CHARS = 50_000


@dataclass(frozen=True)
class Plan:
    """What the router would do, without calling any backend."""

    decision: Decision
    findings: Tuple[Finding, ...]
    detector_ms: float
    segment_count: int


@dataclass(frozen=True)
class ChatResult:
    text: str
    route: Route
    model: str
    reasons: Tuple[str, ...]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    request_id: str
    fallback_used: bool
    cost_usd: float
    decision: Decision
    finish_reason: str = "stop"


class PrivacyRouter:
    def __init__(
        self,
        backends: Mapping[Route, Backend],
        *,
        registry: Optional[ModelRegistry] = None,
        detectors: Optional[Sequence[Detector]] = None,
        policy: RouterPolicy = DEFAULT_POLICY,
        audit: Optional[AuditLogger] = None,
        breakers: Optional[Mapping[Route, CircuitBreaker]] = None,
        max_input_chars: int = 1_000_000,
    ) -> None:
        missing = [r.value for r in Route if r not in backends]
        if missing:
            raise ValueError(f"backends missing for routes: {', '.join(missing)}")
        self._backends: Dict[Route, Backend] = dict(backends)
        self._registry = registry or ModelRegistry.default()
        self._detectors: Tuple[Detector, ...] = tuple(detectors) if detectors is not None else default_detectors()
        self._policy = policy
        self._audit = audit or AuditLogger()
        self._breakers: Dict[Route, CircuitBreaker] = (
            dict(breakers) if breakers is not None else {r: CircuitBreaker(r.value) for r in Route}
        )
        self._max_input_chars = max_input_chars

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #

    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None, **overrides: Any) -> "PrivacyRouter":
        s = settings or Settings.from_env()
        reg = s.registry
        if s.use_fake_backends:
            backends: Dict[Route, Backend] = {r: FakeBackend(reg.spec(r).id) for r in Route}
        else:
            backends = {
                Route.LOCAL: OllamaBackend(
                    reg.spec(Route.LOCAL).id, base_url=s.ollama_base_url, timeout_s=s.local_timeout_s
                ),
                Route.CLOUD_CHEAP: CloudKeyswapBackend(
                    reg.spec(Route.CLOUD_CHEAP).id,
                    base_url=s.cloud_base_url,
                    api_key=s.cloud_api_key,
                    timeout_s=s.cloud_timeout_s,
                ),
                Route.CLOUD_STRONG: CloudKeyswapBackend(
                    reg.spec(Route.CLOUD_STRONG).id,
                    base_url=s.cloud_base_url,
                    api_key=s.cloud_api_key,
                    timeout_s=s.cloud_timeout_s,
                ),
            }
        breakers = {
            r: CircuitBreaker(
                r.value,
                failure_threshold=s.breaker_failure_threshold,
                recovery_timeout=s.breaker_recovery_timeout_s,
            )
            for r in Route
        }
        audit = AuditLogger([JsonlFileSink(s.audit_path)] if s.audit_path else [LoggingSink()])
        kwargs: Dict[str, Any] = dict(
            registry=reg,
            policy=RouterPolicy(strong_threshold=s.strong_threshold),
            audit=audit,
            breakers=breakers,
            max_input_chars=s.max_input_chars,
        )
        kwargs.update(overrides)
        return cls(backends, **kwargs)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    def breaker_states(self) -> Dict[str, str]:
        return {r.value: self._breakers[r].state.value for r in Route}

    # ------------------------------------------------------------------ #
    # Planning (no network)
    # ------------------------------------------------------------------ #

    def _plan_segments(self, segments: List[Segment]) -> Plan:
        started = time.perf_counter()
        findings: Optional[Tuple[Finding, ...]]
        try:
            findings = scan_segments(segments, self._detectors)
        except Exception:
            findings = None  # uncertain state -> LOCAL
        complexity: Optional[Complexity]
        try:
            complexity = score_complexity(segments)
        except Exception:
            complexity = None  # uncertain state -> LOCAL
        detector_ms = (time.perf_counter() - started) * 1000.0
        decision = decide(findings, complexity, self._policy)
        return Plan(decision, findings or (), detector_ms, len(segments))

    def plan(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        attachments: Iterable[AttachmentLike] = (),
        context: Iterable[str] = (),
    ) -> Plan:
        """Dry run: scan and decide, without contacting any backend."""
        segments = build_segments(messages, attachments, context)
        self._check_size(segments)
        return self._plan_segments(segments)

    def _check_size(self, segments: Sequence[Segment]) -> None:
        if total_text_chars(segments) > self._max_input_chars:
            raise InputTooLargeError("request text exceeds the configured limit")

    # ------------------------------------------------------------------ #
    # Chat
    # ------------------------------------------------------------------ #

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        attachments: Iterable[AttachmentLike] = (),
        context: Iterable[str] = (),
        **params: Any,
    ) -> ChatResult:
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:16]
        attachments = list(attachments)
        context = list(context)

        segments = build_segments(messages, attachments, context)
        self._check_size(segments)
        outgoing = build_outgoing(messages, attachments, context)
        request = CompletionRequest(
            messages=outgoing,
            params={k: v for k, v in params.items() if k in _PASSTHROUGH_PARAMS and v is not None},
        )

        if total_text_chars(segments) > _THREAD_SCAN_CHARS:
            # ~1 MB/s scan speed: keep big inputs off the event loop.
            plan = await asyncio.to_thread(self._plan_segments, segments)
        else:
            plan = self._plan_segments(segments)
        decision = plan.decision

        attempted: List[str] = []
        notes: List[str] = []
        outcome = "INTERNAL_ERROR"
        result: Optional[CompletionResult] = None
        used: Optional[Route] = None

        try:
            for route in decision.candidates:
                breaker = self._breakers[route]
                if not breaker.allow():
                    notes.append(f"BREAKER_OPEN_{route.value}")
                    if route is Route.LOCAL:
                        outcome = "LOCAL_UNAVAILABLE"
                        raise LocalBackendUnavailable("local backend circuit breaker is open")
                    continue
                attempted.append(route.value)
                try:
                    result = await self._backends[route].complete(request)
                except BackendUnavailable as exc:
                    breaker.record_failure()
                    notes.append(f"BACKEND_FAILED_{route.value}")
                    if route is Route.LOCAL:
                        outcome = "LOCAL_UNAVAILABLE"
                        raise LocalBackendUnavailable("local backend is unavailable") from None
                    continue
                except BackendRequestError:
                    breaker.release()
                    outcome = "REQUEST_REJECTED"
                    raise
                except BaseException:
                    breaker.release()
                    outcome = "INTERNAL_ERROR"
                    raise
                breaker.record_success()
                used = route
                outcome = "OK"
                break

            if result is None or used is None:
                outcome = "NO_BACKEND_AVAILABLE"
                raise NoBackendAvailable("no allowed backend is currently available")
        except BaseException:
            self._emit(
                request_id, decision, None, None, outcome, attempted, notes, plan, started, 0, 0, False, 0.0
            )
            raise

        usage_estimated = result.prompt_tokens is None or result.completion_tokens is None
        prompt_tokens = (
            result.prompt_tokens
            if result.prompt_tokens is not None
            else sum(estimate_tokens(message_text(m)) for m in outgoing)
        )
        completion_tokens = (
            result.completion_tokens if result.completion_tokens is not None else estimate_tokens(result.text)
        )
        cost = self._registry.cost(used, prompt_tokens, completion_tokens)
        fallback_used = used is not decision.route
        latency_ms = self._emit(
            request_id, decision, used, result.model, outcome, attempted, notes, plan, started,
            prompt_tokens, completion_tokens, usage_estimated, cost,
        )
        return ChatResult(
            text=result.text,
            route=used,
            model=result.model,
            reasons=decision.reasons + (("FALLBACK_USED",) if fallback_used else ()),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            request_id=request_id,
            fallback_used=fallback_used,
            cost_usd=cost,
            decision=decision,
            finish_reason=result.finish_reason,
        )

    def chat_sync(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> ChatResult:
        """Blocking wrapper around :meth:`chat`. Not usable from a running event loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.chat(messages, **kwargs))
        raise RuntimeError("chat_sync() cannot be called from a running event loop; use `await chat()`")

    async def aclose(self) -> None:
        for backend in self._backends.values():
            await backend.aclose()

    # ------------------------------------------------------------------ #
    # Audit
    # ------------------------------------------------------------------ #

    def _emit(
        self,
        request_id: str,
        decision: Decision,
        used: Optional[Route],
        model: Optional[str],
        outcome: str,
        attempted: List[str],
        notes: List[str],
        plan: Plan,
        started: float,
        prompt_tokens: int,
        completion_tokens: int,
        usage_estimated: bool,
        cost: float,
    ) -> float:
        latency_ms = (time.perf_counter() - started) * 1000.0
        fallback_used = used is not None and used is not decision.route
        reasons = list(decision.reasons) + notes + (["FALLBACK_USED"] if fallback_used else [])
        self._audit.emit(
            AuditRecord.build(
                request_id=request_id,
                route=(used or decision.route).value,
                model=model or self._registry.spec(decision.route).id,
                outcome=outcome,
                reasons=reasons,
                attempted_routes=attempted,
                fallback_used=fallback_used,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                usage_estimated=usage_estimated,
                latency_ms=latency_ms,
                detector_ms=plan.detector_ms,
                cost_usd=cost,
                segment_count=plan.segment_count,
                finding_count=len(plan.findings),
            )
        )
        return latency_ms
