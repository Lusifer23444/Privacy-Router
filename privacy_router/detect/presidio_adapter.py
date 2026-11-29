"""Optional Microsoft Presidio adapter.

Install with ``pip install "privacy-router[presidio]"`` and a spaCy model
(``python -m spacy download en_core_web_lg``). The adapter plugs into the
same ``Detector`` interface as ``RuleDetector``, so the router logic is
unchanged.

PERSON and LOCATION are not enabled by default: NER models fire on ordinary
names and cities, and a privacy-first policy that routes every mention of
"Paris" local would defeat the cost goal.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence

from ..types import Category, Finding

DEFAULT_ENTITIES = (
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "US_BANK_NUMBER",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "UK_NHS",
    "MEDICAL_LICENSE",
    "CRYPTO",
    "IP_ADDRESS",
)


class PresidioDetector:
    name = "presidio"

    def __init__(
        self,
        *,
        entities: Sequence[str] = DEFAULT_ENTITIES,
        score_threshold: float = 0.6,
        language: str = "en",
        analyzer: Optional[Any] = None,
    ) -> None:
        if analyzer is None:
            try:
                from presidio_analyzer import AnalyzerEngine  # type: ignore
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    "presidio-analyzer is not installed. "
                    'Install it with: pip install "privacy-router[presidio]"'
                ) from exc
            analyzer = AnalyzerEngine()
        self._analyzer = analyzer
        self._entities = list(entities)
        self._threshold = score_threshold
        self._language = language

    def scan(self, segment_index: int, text: str) -> List[Finding]:
        results = self._analyzer.analyze(
            text=text, entities=self._entities, language=self._language
        )
        findings: List[Finding] = []
        for r in results:
            score = float(getattr(r, "score", 0.0))
            if score < self._threshold:
                continue
            entity = re.sub(r"[^A-Z0-9_]", "_", str(getattr(r, "entity_type", "UNKNOWN")).upper())
            findings.append(
                Finding(
                    code=f"PRESIDIO_{entity}"[:60],
                    category=Category.PRESIDIO,
                    detector=self.name,
                    segment_index=segment_index,
                    start=int(getattr(r, "start", 0)),
                    end=int(getattr(r, "end", 0)),
                    confidence=score,
                )
            )
        return findings
