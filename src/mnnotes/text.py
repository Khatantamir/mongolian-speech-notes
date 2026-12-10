"""Text normalisation for scoring Mongolian (Cyrillic) ASR output.

WER is only meaningful if reference and hypothesis are normalised the same
way. FLEURS references are already lower-cased and mostly punctuation-free,
while Whisper emits casing, punctuation and sometimes Latin transliteration,
so both sides go through :func:`normalize` before scoring.
"""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")

# Characters that look identical but come from different code points.
_EQUIV = str.maketrans({
    "ё": "е",
    "’": "'",
    " ": " ",
})


def normalize(text: str) -> str:
    """Lower-case, NFC, drop punctuation/symbols, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).lower().translate(_EQUIV)
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S"):
            out.append(" ")
        else:
            out.append(ch)
    return _WS.sub(" ", "".join(out)).strip()


def cyrillic_share(text: str) -> float:
    """Share of letters that are Cyrillic (Whisper sometimes answers in Latin
    transliteration or another language when it misidentifies Mongolian)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if "CYRILLIC" in unicodedata.name(c, ""))
    return cyr / len(letters)
