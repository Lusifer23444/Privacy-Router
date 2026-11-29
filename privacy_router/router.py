"""The decision engine.

``decide`` is a pure function: ``findings + complexity -> Decision``. It does
no I/O, reads no clock, logs nothing, and knows nothing about backends.
``score_complexity`` is likewise pure: segments in, a score and signal names
out.

Waterfall (first match wins):

1. findings is ``None`` or complexity is ``None``      -> LOCAL (uncertain state)
2. any ``DETECTOR_ERROR`` / ``UNINSPECTABLE_CONTENT``  -> LOCAL (fail closed)
3. any other finding                                   -> LOCAL (sensitive)
4. complexity >= threshold                             -> CLOUD_STRONG, fallback CLOUD_CHEAP
5. otherwise                                           -> CLOUD_CHEAP, fallback CLOUD_STRONG
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from .detect import DETECTOR_ERROR, UNINSPECTABLE_CONTENT
from .messages import estimate_tokens
from .types import Complexity, Decision, Finding, Route, Segment

# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RouterPolicy:
    #: complexity score at or above which a clean request goes to CLOUD_STRONG
    strong_threshold: float = 0.5
    #: allow CLOUD_CHEAP -> CLOUD_STRONG when the cheap breaker is open
    cheap_may_fall_back_to_strong: bool = True
    #: allow CLOUD_STRONG -> CLOUD_CHEAP when the strong breaker is open
    strong_may_fall_back_to_cheap: bool = True


DEFAULT_POLICY = RouterPolicy()

# --------------------------------------------------------------------------- #
# Complexity heuristics
# --------------------------------------------------------------------------- #

#: Only the first N characters are pattern-scanned; length is measured on all.
MAX_SCORED_CHARS = 30_000

_CODE_FENCE = re.compile(r"```|~~~")
_CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from \w[\w.]* import |function |const |let |var |public |private |"
    r"#include|using namespace|SELECT |INSERT INTO|CREATE TABLE|@\w+\s*$|\w+\s*\([^)]*\)\s*\{)",
    re.MULTILINE,
)
_TRACEBACK = re.compile(
    r"Traceback \(most recent call last\)|Exception in thread|panic:|segmentation fault|\bat \S+\.\S+\(.*:\d+\)",
    re.IGNORECASE,
)
_CODING_TASK = re.compile(
    r"\b(?:implement|refactor|debug|unit tests?|algorithm|time complexity|big[- ]?o|optimi[sz]e|"
    r"stack ?trace|compile error|segfault|race condition|deadlock|memory leak|"
    r"write (?:a |an |the )?(?:\w+ ){0,3}(?:function|class|script|program|query|regex|module|test suite)|"
    r"fix (?:this|the) (?:bug|error|issue))\b",
    re.IGNORECASE,
)
_LANGUAGE_OR_TOOL = re.compile(
    r"\b(?:python|rust|golang|java|javascript|typescript|c\+\+|c#|sql|bash|kotlin|swift|"
    r"react|fastapi|django|kubernetes|docker|terraform|postgres(?:ql)?|redis|kafka)\b",
    re.IGNORECASE,
)
_ARCHITECTURE = re.compile(
    r"\b(?:system design|architecture|architectural|microservices?|distributed|scalab\w*|high availability|"
    r"fault[- ]toleran\w*|trade-?offs?|event[- ]driven|load balanc\w*|shard\w*|consensus|cap theorem|"
    r"data pipeline|schema design|multi-tenant|rate limiter|idempoten\w*)\b",
    re.IGNORECASE,
)
_DESIGN_VERB = re.compile(r"\b(?:design|architect|blueprint)\b", re.IGNORECASE)
_REASONING = re.compile(
    r"\b(?:step[- ]by[- ]step|prove|proof|derive|derivation|analy[sz]e|compare and contrast|pros and cons|"
    r"critique|evaluate|rigorous\w*|edge cases|first principles|root cause|theorem|lemma)\b",
    re.IGNORECASE,
)
_HINDI_TECH = re.compile(
    r"code likho|code likh|design karo|samjhao step|आर्किटेक्चर|एल्गोरिदम|कोड लिख|डिज़ाइन कर|"
    r"माइक्रोसर्विस|प्रोग्राम लिख",
    re.IGNORECASE,
)
_NUMBERED_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+\S", re.MULTILINE)

_W_CODE_FENCE = 0.6
_W_CODE_LINES = 0.4
_W_TRACEBACK = 0.4
_W_CODING_TASK = 0.4
_W_LANGUAGE = 0.2
_W_ARCH_ONE = 0.35
_W_ARCH_MANY = 0.55
_W_DESIGN_VERB = 0.25
_W_REASONING_ONE = 0.3
_W_REASONING_MANY = 0.5
_W_HINDI_TECH = 0.2
_W_LONG = 0.15
_W_VERY_LONG = 0.35
_W_MULTIPART = 0.1


def score_complexity(segments: Sequence[Segment]) -> Complexity:
    """Heuristic 0..1 complexity score. Pure; returns signal names, not text.

    Signals are combined with noisy-OR, ``1 - prod(1 - w)``, so one weak
    signal never tips a request into the strong tier on its own, while two or
    three independent ones do.
    """
    texts = [s.text for s in segments if s.inspectable and s.text]
    total_chars = sum(len(t) for t in texts)
    est_tokens = sum(estimate_tokens(t) for t in texts)
    sample = "\n".join(texts)[:MAX_SCORED_CHARS]

    signals: List[Tuple[str, float]] = []

    if _CODE_FENCE.search(sample):
        signals.append(("code_fence", _W_CODE_FENCE))
    if len(_CODE_LINE.findall(sample)) >= 2:
        signals.append(("code_lines", _W_CODE_LINES))
    if _TRACEBACK.search(sample):
        signals.append(("traceback", _W_TRACEBACK))
    if _CODING_TASK.search(sample):
        signals.append(("coding_task", _W_CODING_TASK))
    if _LANGUAGE_OR_TOOL.search(sample):
        signals.append(("language_or_tool", _W_LANGUAGE))

    arch_terms = {m.group().lower() for m in _ARCHITECTURE.finditer(sample)}
    if arch_terms:
        signals.append(("architecture", _W_ARCH_MANY if len(arch_terms) >= 2 else _W_ARCH_ONE))
    if _DESIGN_VERB.search(sample):
        signals.append(("design_verb", _W_DESIGN_VERB))
    reasoning_terms = {re.sub(r"[- ]+", " ", m.group().lower()) for m in _REASONING.finditer(sample)}
    if reasoning_terms:
        signals.append(("reasoning", _W_REASONING_MANY if len(reasoning_terms) >= 2 else _W_REASONING_ONE))
    if _HINDI_TECH.search(sample):
        signals.append(("hindi_tech", _W_HINDI_TECH))

    if est_tokens >= 1500:
        signals.append(("very_long_input", _W_VERY_LONG))
    elif est_tokens >= 400:
        signals.append(("long_input", _W_LONG))

    if sample.count("?") >= 3 or len(_NUMBERED_ITEM.findall(sample)) >= 3:
        signals.append(("multi_part", _W_MULTIPART))

    remaining = 1.0
    for _, weight in signals:
        remaining *= 1.0 - weight
    score = round(1.0 - remaining, 4)
    return Complexity(score=score, signals=tuple(name for name, _ in signals), est_tokens=est_tokens)


# --------------------------------------------------------------------------- #
# Decision
# --------------------------------------------------------------------------- #

_FAIL_CLOSED_CODES = frozenset({DETECTOR_ERROR, UNINSPECTABLE_CONTENT})


def decide(
    findings: Optional[Iterable[Finding]],
    complexity: Optional[Complexity],
    policy: RouterPolicy = DEFAULT_POLICY,
) -> Decision:
    """Pure waterfall decision. See the module docstring."""
    local = (Route.LOCAL,)

    # 1. Uncertain state: we could not produce one of our inputs.
    if findings is None or complexity is None:
        return Decision(
            route=Route.LOCAL,
            reasons=("UNCERTAIN_STATE", "ROUTE_LOCAL_FAIL_CLOSED"),
            candidates=local,
            fail_closed=True,
            complexity=None if complexity is None else complexity.score,
        )

    found = tuple(findings)
    score = complexity.score

    # 2. The scan itself cannot be trusted.
    scan_failures = sorted({f.code for f in found if f.code in _FAIL_CLOSED_CODES})
    if scan_failures:
        reasons = tuple(scan_failures) + ("ROUTE_LOCAL_FAIL_CLOSED",)
        return Decision(Route.LOCAL, reasons, local, fail_closed=True, complexity=score)

    # 3. Sensitive content.
    if found:
        codes = sorted({f"FOUND_{f.code}" for f in found})
        reasons = ("SENSITIVE_CONTENT",) + tuple(codes) + ("ROUTE_LOCAL_SENSITIVE",)
        return Decision(Route.LOCAL, reasons, local, fail_closed=False, complexity=score)

    # 4 / 5. Clean request: choose by complexity, with an allowed fallback.
    if score >= policy.strong_threshold:
        candidates: Tuple[Route, ...] = (Route.CLOUD_STRONG,)
        if policy.strong_may_fall_back_to_cheap:
            candidates += (Route.CLOUD_CHEAP,)
        return Decision(
            Route.CLOUD_STRONG, ("CLEAN", "COMPLEX", "ROUTE_CLOUD_STRONG"), candidates, complexity=score
        )

    candidates = (Route.CLOUD_CHEAP,)
    if policy.cheap_may_fall_back_to_strong:
        candidates += (Route.CLOUD_STRONG,)
    return Decision(
        Route.CLOUD_CHEAP, ("CLEAN", "SIMPLE", "ROUTE_CLOUD_CHEAP"), candidates, complexity=score
    )
