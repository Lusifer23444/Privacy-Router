"""Rule-based detector: checksummed IDs, payment cards, secrets, keywords.

Design notes
------------
* Precision first where a checksum exists. A 12-digit number is only reported
  as Aadhaar if it passes Verhoeff; a 13-19 digit number is only reported as a
  card if it passes Luhn and has a plausible network prefix.
* Every pattern that starts with a character class is guarded by a lookbehind
  so scanning a long run of word characters stays linear instead of quadratic.
* Keyword rules are the low-precision, high-recall tier. They exist because
  the policy is fail-closed: a message that talks about someone's blood report
  or bank account number should stay local even when no structured value is
  present.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, Iterator, List, Optional, Pattern, Sequence, Tuple

from ..types import Category, Finding
from .checksums import luhn_valid, verhoeff_valid
from .normalize import normalize_text

# A raw hit: (code, category, start, end, confidence)
Hit = Tuple[str, Category, int, int, float]

MAX_HITS_PER_RULE = 20

# --------------------------------------------------------------------------- #
# Structured identifiers
# --------------------------------------------------------------------------- #

_AADHAAR_RE = re.compile(r"(?<!\d)(?<!\d[ \-])[2-9]\d{3}[ \-]?\d{4}[ \-]?\d{4}(?![ \-]?\d)")
_CARD_RE = re.compile(r"(?<!\d)(?<!\d[ \-])\d(?:[ \-]?\d){12,18}(?![ \-]?\d)")
_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")
_IFSC_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{4}0(?=[A-Z0-9]{0,5}\d)[A-Z0-9]{6}(?![A-Za-z0-9])")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}"
)
_PHONE_IN_RE = re.compile(
    r"(?<![\d])(?<!\d[ \-])(?:(?:\+91|91|0)[ \-]?)?[6-9]\d{4}[ \-]?\d{5}(?![ \-]?\d)"
)
# user@handle where the handle has no dot. Email domains always contain a dot,
# and the lookahead rejects "user@gmail" when it is the start of "user@gmail.com".
_UPI_RE = re.compile(
    r"(?<![A-Za-z0-9._\-@])[A-Za-z0-9._\-]{2,64}@([A-Za-z][A-Za-z0-9]{1,30})(?![A-Za-z0-9\-@]|\.[A-Za-z0-9])"
)

# PAN: the 4th character encodes the holder type.
_PAN_HOLDER_TYPES = frozenset("PCHFATBLJG")

# Real PSP / bank handles seen in UPI IDs (non-exhaustive; extendable).
KNOWN_UPI_HANDLES = frozenset(
    {
        "ybl", "ibl", "axl", "okaxis", "oksbi", "okhdfcbank", "okicici", "paytm", "apl",
        "upi", "sbi", "hdfcbank", "icici", "axisbank", "pnb", "boi", "cnrb", "barodampay",
        "fbl", "rbl", "yesbank", "idfcfirst", "idfcbank", "kotak", "freecharge", "ikwik",
        "jupiteraxis", "postbank", "aubank", "indus", "unionbank", "ptsbi", "pthdfc",
        "ptyes", "ptaxis", "okbizaxis", "pingpay", "waicici", "wahdfcbank", "waaxis",
        "wasbi", "airtel", "airtelpaymentsbank", "jio", "slice", "fam", "naviaxis",
        "abfspay", "yapl", "axisb", "cmsidfc", "dbs", "citi", "hsbc", "sc", "uboi",
        "iob", "centralbank", "canarabank", "kvb", "tjsb", "bandhan", "federal",
    }
)
# Handles that are really mail providers or generic words, never UPI.
NON_UPI_HANDLES = frozenset(
    {
        "gmail", "yahoo", "outlook", "hotmail", "icloud", "live", "msn", "aol", "ymail",
        "proton", "protonmail", "zoho", "rediffmail", "mail", "gmx", "fastmail",
        "localhost", "example", "host", "server", "home", "work", "local", "domain",
        "company", "office", "email", "test", "github", "gitlab", "bitbucket",
    }
)

_CARD_FIRST_DIGITS = frozenset("23456")
_CARD_TWO_DIGIT_PREFIXES = frozenset({"81", "82"})


def _digits_only(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def _aadhaar_hits(text: str) -> Iterator[Hit]:
    for m in _AADHAAR_RE.finditer(text):
        if verhoeff_valid(_digits_only(m.group())):
            yield ("AADHAAR", Category.GOV_ID, m.start(), m.end(), 1.0)


def _card_hits(text: str) -> Iterator[Hit]:
    for m in _CARD_RE.finditer(text):
        digits = _digits_only(m.group())
        if not 13 <= len(digits) <= 19:
            continue
        if digits[0] not in _CARD_FIRST_DIGITS and digits[:2] not in _CARD_TWO_DIGIT_PREFIXES:
            continue
        if luhn_valid(digits):
            yield ("PAYMENT_CARD", Category.FINANCIAL, m.start(), m.end(), 1.0)


def _pan_hits(text: str) -> Iterator[Hit]:
    for m in _PAN_RE.finditer(text):
        if m.group()[3].upper() in _PAN_HOLDER_TYPES:
            yield ("PAN", Category.GOV_ID, m.start(), m.end(), 0.95)


def _ifsc_hits(text: str) -> Iterator[Hit]:
    for m in _IFSC_RE.finditer(text):
        yield ("IFSC", Category.FINANCIAL, m.start(), m.end(), 0.9)


def _email_hits(text: str) -> Iterator[Hit]:
    for m in _EMAIL_RE.finditer(text):
        yield ("EMAIL", Category.CONTACT, m.start(), m.end(), 1.0)


def _phone_hits(text: str) -> Iterator[Hit]:
    for m in _PHONE_IN_RE.finditer(text):
        yield ("PHONE_IN", Category.CONTACT, m.start(), m.end(), 0.85)


def _make_upi_hits(extra_handles: frozenset) -> Callable[[str], Iterator[Hit]]:
    known = KNOWN_UPI_HANDLES | extra_handles

    def _upi_hits(text: str) -> Iterator[Hit]:
        for m in _UPI_RE.finditer(text):
            handle = m.group(1).lower()
            if handle in NON_UPI_HANDLES:
                continue
            confidence = 1.0 if handle in known else 0.7
            yield ("UPI_ID", Category.FINANCIAL, m.start(), m.end(), confidence)

    return _upi_hits


# --------------------------------------------------------------------------- #
# Developer secrets
# --------------------------------------------------------------------------- #

_B64URL = r"[A-Za-z0-9_\-]"

SECRET_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    # OpenAI / Anthropic style: sk-..., sk-proj-..., sk-ant-... (must contain a digit)
    ("SECRET_SK_KEY", re.compile(r"\bsk-(?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9_\-]{20,}")),
    ("SECRET_STRIPE_KEY", re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("SECRET_GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("SECRET_GITLAB_TOKEN", re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}")),
    ("SECRET_GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}")),
    ("SECRET_SLACK_TOKEN", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}")),
    ("SECRET_AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("SECRET_HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("SECRET_BEARER_TOKEN", re.compile(r"\b[Bb]earer\s+(?=[A-Za-z0-9\-._~+/]*\d)[A-Za-z0-9\-._~+/]{20,}={0,2}")),
    ("SECRET_JWT", re.compile(rf"\beyJ{_B64URL}{{10,}}\.eyJ{_B64URL}{{10,}}\.{_B64URL}{{10,}}")),
    ("SECRET_PRIVATE_KEY", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")),
    (
        "SECRET_CREDENTIAL_URL",
        re.compile(r"(?<![A-Za-z0-9+.\-])[A-Za-z][A-Za-z0-9+.\-]{1,20}://[^\s:/@]+:[^\s@/]+@[^\s/]+"),
    ),
)

_ASSIGNMENT_RE = re.compile(
    r"\b(?:api[_\- ]?key|secret(?:[_\- ]?key)?|access[_\- ]?token|auth[_\- ]?token|password|passwd|pwd)\b"
    r"[\"']?\s*[:=]\s*[\"']?([^\s\"']{8,})",
    re.IGNORECASE,
)
_PLACEHOLDER_VALUE_RE = re.compile(
    r"^(?:os\.|process\.|env|getenv|config|settings|\$|\{|<|\[|none|null|true|false|your[_\-]|x{3,}|\*{3,}|\.{3,}|changeme|example)",
    re.IGNORECASE,
)


def _secret_hits(text: str) -> Iterator[Hit]:
    for code, pattern in SECRET_PATTERNS:
        for m in pattern.finditer(text):
            yield (code, Category.SECRET, m.start(), m.end(), 1.0)
    for m in _ASSIGNMENT_RE.finditer(text):
        if _PLACEHOLDER_VALUE_RE.match(m.group(1)):
            continue
        yield ("SECRET_ASSIGNMENT", Category.SECRET, m.start(), m.end(), 0.8)


# --------------------------------------------------------------------------- #
# Keywords (English, Hinglish, Hindi)
# --------------------------------------------------------------------------- #

BANKING_KEYWORDS: Tuple[str, ...] = (
    "account number", "account no", "card number", "cvv", "cvc", "ifsc", "routing number",
    "sort code", "swift code", "iban", "upi pin", "atm pin", "mpin", "net banking",
    "netbanking", "internet banking", "bank statement", "account balance", "passbook",
    "one time password", "one-time password", "otp", "bank login",
    # Hinglish
    "khata number", "khate number", "bank khata", "khata sankhya",
    # Hindi
    "बैंक खाता", "खाता संख्या", "खाता नंबर", "क्रेडिट कार्ड नंबर", "डेबिट कार्ड नंबर",
    "ओटीपी", "पासवर्ड", "यूपीआई पिन",
)

IDENTITY_KEYWORDS: Tuple[str, ...] = (
    "aadhaar", "aadhar", "adhaar", "pan card", "pan number", "voter id", "ration card",
    "passport number", "driving licence number", "driving license number",
    # Hindi
    "आधार", "पैन कार्ड", "पैन नंबर", "वोटर आईडी", "राशन कार्ड",
)

MEDICAL_KEYWORDS: Tuple[str, ...] = (
    "diagnosed with", "diagnosis", "prescription", "prescribed", "medical record",
    "medical history", "health record", "lab report", "blood test", "blood report",
    "blood pressure", "blood sugar", "hba1c", "mri scan", "ct scan", "chemotherapy",
    "hiv", "diabetes", "diabetic", "insulin", "antidepressant", "my symptoms",
    "patient record", "patient id", "discharge summary", "medication", "dosage",
    "biopsy", "cholesterol", "thyroid",
    # Hinglish
    "bimari", "bimaari", "dawai", "dawaai", "ilaaj", "ilaj", "mareez", "sugar ki bimari",
    # Hindi
    "बीमारी", "दवाई", "मरीज", "इलाज", "डायबिटीज", "कैंसर", "ब्लड प्रेशर", "डॉक्टर की पर्ची",
    "मेडिकल रिपोर्ट",
)


def _compile_keywords(phrases: Sequence[str]) -> Optional[Pattern[str]]:
    """One alternation regex. ASCII phrases get alphanumeric boundaries so
    "hiv" does not fire inside "archive"; non-ASCII phrases are substring
    matches because ``\\b`` is unreliable around Devanagari combining marks."""
    parts: List[str] = []
    for phrase in phrases:
        norm = normalize_text(phrase.lower())
        escaped = r"\s+".join(re.escape(w) for w in norm.split())
        if norm.isascii():
            parts.append(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])")
        else:
            parts.append(escaped)
    if not parts:
        return None
    return re.compile("|".join(parts), re.IGNORECASE)


_KEYWORD_RULES: Tuple[Tuple[str, Category, Optional[Pattern[str]]], ...] = (
    ("KEYWORD_BANKING", Category.KEYWORD_BANKING, _compile_keywords(BANKING_KEYWORDS)),
    ("KEYWORD_IDENTITY", Category.KEYWORD_IDENTITY, _compile_keywords(IDENTITY_KEYWORDS)),
    ("KEYWORD_MEDICAL", Category.KEYWORD_MEDICAL, _compile_keywords(MEDICAL_KEYWORDS)),
)


def _keyword_hits(text: str) -> Iterator[Hit]:
    for code, category, pattern in _KEYWORD_RULES:
        if pattern is None:
            continue
        m = pattern.search(text)  # first hit per category is enough to route local
        if m:
            yield (code, category, m.start(), m.end(), 0.6)


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #


class RuleDetector:
    """The built-in detector. Stateless and safe to share across threads."""

    name = "rules"

    def __init__(
        self,
        *,
        gov_ids: bool = True,
        financial: bool = True,
        secrets: bool = True,
        contact_pii: bool = True,
        keywords: bool = True,
        extra_upi_handles: Iterable[str] = (),
    ) -> None:
        extra = frozenset(h.lower() for h in extra_upi_handles)
        rules: List[Callable[[str], Iterator[Hit]]] = []
        if gov_ids:
            rules += [_aadhaar_hits, _pan_hits]
        if financial:
            rules += [_card_hits, _ifsc_hits, _make_upi_hits(extra)]
        if secrets:
            rules.append(_secret_hits)
        if contact_pii:
            rules += [_email_hits, _phone_hits]
        if keywords:
            rules.append(_keyword_hits)
        self._rules = tuple(rules)

    def scan(self, segment_index: int, text: str) -> List[Finding]:
        """Scan one already-normalised segment."""
        findings: List[Finding] = []
        for rule in self._rules:
            count = 0
            for code, category, start, end, confidence in rule(text):
                findings.append(
                    Finding(
                        code=code,
                        category=category,
                        detector=self.name,
                        segment_index=segment_index,
                        start=start,
                        end=end,
                        confidence=confidence,
                    )
                )
                count += 1
                if count >= MAX_HITS_PER_RULE:
                    break
        return findings
