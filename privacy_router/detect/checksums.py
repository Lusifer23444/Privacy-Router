"""Exact checksum algorithms used to cut false positives.

* Verhoeff - the check-digit scheme used by 12-digit Aadhaar numbers.
* Luhn     - payment cards (ISO/IEC 7812).
"""

from __future__ import annotations

# Verhoeff multiplication (d), permutation (p) and inverse (inv) tables.
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def _digits(value: str) -> list:
    return [int(c) for c in value]


def verhoeff_valid(number: str) -> bool:
    """True if ``number`` (digits only, check digit last) passes Verhoeff."""
    if not number or not number.isascii() or not number.isdigit():
        return False
    c = 0
    for i, digit in enumerate(reversed(_digits(number))):
        c = _D[c][_P[i % 8][digit]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    """Check digit to append to ``payload`` so the result validates."""
    if not payload or not payload.isascii() or not payload.isdigit():
        raise ValueError("payload must be a non-empty digit string")
    c = 0
    for i, digit in enumerate(reversed(_digits(payload))):
        c = _D[c][_P[(i + 1) % 8][digit]]
    return str(_INV[c])


def luhn_valid(number: str) -> bool:
    """True if ``number`` (digits only) passes the Luhn mod-10 check."""
    if not number or not number.isascii() or not number.isdigit():
        return False
    total = 0
    for i, digit in enumerate(reversed(_digits(number))):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def luhn_check_digit(payload: str) -> str:
    """Check digit to append to ``payload`` so the result passes Luhn."""
    if not payload or not payload.isascii() or not payload.isdigit():
        raise ValueError("payload must be a non-empty digit string")
    total = 0
    for i, digit in enumerate(reversed(_digits(payload))):
        if i % 2 == 0:  # these digits get doubled once the check digit is appended
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return str((10 - total % 10) % 10)
