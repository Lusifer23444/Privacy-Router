"""Text normalisation applied before pattern matching.

Closes cheap evasions: full-width digits, Devanagari/Arabic-Indic digits, and
zero-width characters inserted between digits. ASCII text takes a fast path
and is returned untouched.

Offsets in findings refer to the normalised text.
"""

from __future__ import annotations

import unicodedata


def normalize_text(text: str) -> str:
    if text.isascii():
        return text
    text = unicodedata.normalize("NFKC", text)
    out = []
    for ch in text:
        if ch.isascii():
            out.append(ch)
            continue
        category = unicodedata.category(ch)
        if category == "Cf":  # zero-width space/joiner, BOM, soft hyphen, ...
            continue
        if category == "Nd":
            out.append(str(unicodedata.decimal(ch)))
            continue
        out.append(ch)
    return "".join(out)
