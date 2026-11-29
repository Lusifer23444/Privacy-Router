"""Pluggable detection engine.

A detector is any object with a ``name`` and ``scan(segment_index, text)``
returning findings. ``scan_segments`` runs every detector over every segment
and **never raises**: a crashing detector becomes a ``DETECTOR_ERROR`` finding,
which the router turns into a LOCAL decision (fail closed).
"""

from __future__ import annotations

from typing import List, Protocol, Sequence, Tuple, runtime_checkable

from ..types import Category, Finding, Segment
from .normalize import normalize_text
from .rules import RuleDetector

DETECTOR_ERROR = "DETECTOR_ERROR"
UNINSPECTABLE_CONTENT = "UNINSPECTABLE_CONTENT"


@runtime_checkable
class Detector(Protocol):
    name: str

    def scan(self, segment_index: int, text: str) -> Sequence[Finding]: ...


def default_detectors() -> Tuple[Detector, ...]:
    return (RuleDetector(),)


def scan_segments(segments: Sequence[Segment], detectors: Sequence[Detector]) -> Tuple[Finding, ...]:
    """Scan every segment with every detector. Never raises."""
    findings: List[Finding] = []
    for index, segment in enumerate(segments):
        if not segment.inspectable:
            findings.append(
                Finding(UNINSPECTABLE_CONTENT, Category.SYSTEM, "scanner", index)
            )
            continue
        try:
            text = normalize_text(segment.text)
        except Exception:
            findings.append(Finding(DETECTOR_ERROR, Category.SYSTEM, "normalizer", index))
            continue
        for detector in detectors:
            name = getattr(detector, "name", "unknown")
            try:
                findings.extend(detector.scan(index, text))
            except Exception:
                # Deliberately drop the exception: its message could contain text.
                findings.append(Finding(DETECTOR_ERROR, Category.SYSTEM, str(name), index))
    return tuple(findings)


__all__ = [
    "DETECTOR_ERROR",
    "UNINSPECTABLE_CONTENT",
    "Detector",
    "RuleDetector",
    "default_detectors",
    "scan_segments",
]
