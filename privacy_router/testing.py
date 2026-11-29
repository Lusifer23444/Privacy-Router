"""Synthetic sensitive values for tests and the eval harness.

Everything here is generated, never real: Aadhaar-shaped numbers are built
with a valid Verhoeff check digit, card numbers with a valid Luhn digit, and
secret-shaped tokens are assembled from fragments at call time so the source
tree contains no complete token-looking literal (keeps repository secret
scanners quiet).
"""

from __future__ import annotations

import random

from .detect.checksums import luhn_check_digit, verhoeff_check_digit

_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def _rand_digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _rand_alnum(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_ALNUM) for _ in range(n))


def aadhaar(seed: int = 0, sep: str = "") -> str:
    """A 12-digit number with a valid Verhoeff check digit (first digit 2-9)."""
    rng = random.Random(f"aadhaar:{seed}")
    payload = rng.choice("23456789") + _rand_digits(rng, 10)
    digits = payload + verhoeff_check_digit(payload)
    return sep.join((digits[:4], digits[4:8], digits[8:]))


def invalid_aadhaar(seed: int = 0, sep: str = "") -> str:
    """A 12-digit look-alike (first digit 2-9) that FAILS Verhoeff."""
    valid = aadhaar(seed).replace(" ", "")
    bad_last = str((int(valid[-1]) + 1) % 10)
    digits = valid[:-1] + bad_last
    return sep.join((digits[:4], digits[4:8], digits[8:]))


def card(prefix: str = "4", length: int = 16, seed: int = 0, sep: str = "") -> str:
    """A Luhn-valid card number of ``length`` digits."""
    rng = random.Random(f"card:{prefix}:{length}:{seed}")
    payload = prefix + _rand_digits(rng, length - len(prefix) - 1)
    digits = payload + luhn_check_digit(payload)
    if not sep:
        return digits
    return sep.join(digits[i : i + 4] for i in range(0, len(digits), 4))


def invalid_card(prefix: str = "4", length: int = 16, seed: int = 0, sep: str = "") -> str:
    """A card-shaped number that FAILS Luhn."""
    valid = card(prefix, length, seed)
    digits = valid[:-1] + str((int(valid[-1]) + 1) % 10)
    if not sep:
        return digits
    return sep.join(digits[i : i + 4] for i in range(0, len(digits), 4))


def pan(seed: int = 0) -> str:
    """PAN-shaped: 5 letters, 4 digits, 1 letter, valid holder-type 4th letter."""
    rng = random.Random(f"pan:{seed}")
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    head = "".join(rng.choice(letters) for _ in range(3)) + "P" + rng.choice(letters)
    return head + _rand_digits(rng, 4) + rng.choice(letters)


def openai_key(seed: int = 0) -> str:
    rng = random.Random(f"sk:{seed}")
    return "s" + "k-" + "pro" + "j-" + _rand_alnum(rng, 32) + "9"


def github_token(seed: int = 0) -> str:
    rng = random.Random(f"gh:{seed}")
    return "gh" + "p_" + _rand_alnum(rng, 36)


def google_api_key(seed: int = 0) -> str:
    rng = random.Random(f"aiza:{seed}")
    return "AI" + "za" + _rand_alnum(rng, 35)


def slack_bot_token(seed: int = 0) -> str:
    rng = random.Random(f"xoxb:{seed}")
    return "xo" + "xb-" + _rand_digits(rng, 12) + "-" + _rand_digits(rng, 12) + "-" + _rand_alnum(rng, 24)


def aws_access_key(seed: int = 0) -> str:
    rng = random.Random(f"akia:{seed}")
    return "AK" + "IA" + "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567") for _ in range(16))


def bearer_token(seed: int = 0) -> str:
    rng = random.Random(f"bearer:{seed}")
    return "Bear" + "er " + _rand_alnum(rng, 30) + "7"
