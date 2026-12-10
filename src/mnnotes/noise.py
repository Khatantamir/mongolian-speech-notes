"""Simulated ASR errors, used to measure how transcription quality propagates
into note-extraction quality without needing recorded meetings.

Error mix (substitution-heavy, like the Whisper outputs in the ASR
benchmark): a corrupted word is misspelled (60%), dropped (20%) or merged
with the next word (20%). Character edits favour vowels, the most frequent
Whisper confusions on Mongolian (о/ө, у/ү, э/е, а/о).
"""
from __future__ import annotations

import random

_CONFUSE = {"о": "ө", "ө": "о", "у": "ү", "ү": "у", "э": "е", "е": "э",
            "а": "о", "и": "ий", "ы": "и", "х": "г", "г": "х", "д": "т", "т": "д"}


def _misspell(w: str, rng: random.Random) -> str:
    chars = list(w)
    for _ in range(1 + (len(chars) > 6)):
        if not chars:
            break
        i = rng.randrange(len(chars))
        c = chars[i].lower()
        if c in _CONFUSE and rng.random() < 0.7:
            chars[i] = _CONFUSE[c]
        elif rng.random() < 0.5:
            del chars[i]
        else:
            chars.insert(i, rng.choice("аоөуүэеи"))
    return "".join(chars) or w


def corrupt(text: str, word_error_rate: float, seed: int = 0) -> str:
    """Corrupt roughly ``word_error_rate`` of the words in ``text``."""
    if word_error_rate <= 0:
        return text
    rng = random.Random(seed)
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if rng.random() < word_error_rate:
            r = rng.random()
            if r < 0.6:
                out.append(_misspell(w, rng))
            elif r < 0.8:
                pass  # deletion
            elif i + 1 < len(words):
                out.append(w + words[i + 1].lower())
                i += 1
            else:
                out.append(_misspell(w, rng))
        else:
            out.append(w)
        i += 1
    return " ".join(out)


def strip_speakers(text: str) -> str:
    """Remove 'Name:' turn labels — raw ASR output has no diarisation."""
    return " ".join(t for t in text.split() if not t.endswith(":"))
