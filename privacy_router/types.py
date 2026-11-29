"""Core value types.

Everything here is a frozen dataclass or an enum. Nothing in this module
performs I/O, and nothing stores or prints raw sensitive spans: a ``Finding``
records *where* something was found and *what kind of thing* it is, never the
matched text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple


class Route(str, Enum):
    """Where a request is allowed to go."""

    LOCAL = "LOCAL"
    CLOUD_CHEAP = "CLOUD_CHEAP"
    CLOUD_STRONG = "CLOUD_STRONG"


class SegmentKind(str, Enum):
    """Provenance of a piece of text in the request."""

    SYSTEM = "SYSTEM"
    MESSAGE = "MESSAGE"
    ATTACHMENT = "ATTACHMENT"
    RETRIEVED = "RETRIEVED"


class Category(str, Enum):
    """Coarse class of a finding. Used for reason codes and reporting."""

    GOV_ID = "GOV_ID"
    FINANCIAL = "FINANCIAL"
    SECRET = "SECRET"
    CONTACT = "CONTACT"
    KEYWORD_BANKING = "KEYWORD_BANKING"
    KEYWORD_MEDICAL = "KEYWORD_MEDICAL"
    KEYWORD_IDENTITY = "KEYWORD_IDENTITY"
    PRESIDIO = "PRESIDIO"
    # Fail-closed markers: the scan itself could not be trusted.
    SYSTEM = "SYSTEM"


@dataclass(frozen=True, slots=True)
class Segment:
    """One scannable unit of request content.

    ``text`` is excluded from ``repr`` so a stray ``print(segment)`` or an
    exception traceback can never put prompt text into a log line.
    """

    kind: SegmentKind
    text: str = field(repr=False)
    #: False for content we cannot read (images, audio, unknown structures).
    #: Uninspectable content is treated as sensitive (fail closed).
    inspectable: bool = True


@dataclass(frozen=True, slots=True)
class Finding:
    """A detector hit. Carries position and type only, never the matched text.

    Offsets refer to the *normalised* text of the segment (see
    ``privacy_router.detect.normalize``).
    """

    code: str
    category: Category
    detector: str
    segment_index: int
    start: int = 0
    end: int = 0
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class Complexity:
    """Output of the complexity scorer. Signal names only, no text."""

    score: float
    signals: Tuple[str, ...] = ()
    est_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Decision:
    """The router's verdict.

    ``candidates`` is the ordered list of routes the caller may try. For a
    sensitive request it is exactly ``(Route.LOCAL,)`` - a cloud route is never
    a candidate, so no outage can cause a leak.
    """

    route: Route
    reasons: Tuple[str, ...]
    candidates: Tuple[Route, ...]
    fail_closed: bool = False
    complexity: Optional[float] = None
