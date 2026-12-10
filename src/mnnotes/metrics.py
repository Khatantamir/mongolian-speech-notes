"""Word / character error rate with corpus-level aggregation and bootstrap CIs.

Implemented from scratch (Levenshtein alignment) so the scoring is
transparent and unit-tested; results agree with ``jiwer`` on the same inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EditCounts:
    sub: int
    dele: int
    ins: int
    ref_len: int

    @property
    def errors(self) -> int:
        return self.sub + self.dele + self.ins

    def __add__(self, other: "EditCounts") -> "EditCounts":
        return EditCounts(self.sub + other.sub, self.dele + other.dele,
                          self.ins + other.ins, self.ref_len + other.ref_len)


def align(ref: Sequence[str], hyp: Sequence[str]) -> EditCounts:
    """Minimum-edit alignment; ties broken toward substitutions."""
    n, m = len(ref), len(hyp)
    # cost, sub, del, ins for the previous row
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                best = prev[j - 1]
            else:
                c, s, d, a = prev[j - 1]
                best = (c + 1, s + 1, d, a)
            c, s, d, a = prev[j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, a)
            c, s, d, a = cur[j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, a + 1)
            cur.append(best)
        prev = cur
    _, s, d, a = prev[m]
    return EditCounts(s, d, a, n)


def word_counts(ref: str, hyp: str) -> EditCounts:
    return align(ref.split(), hyp.split())


def char_counts(ref: str, hyp: str) -> EditCounts:
    # spaces are not characters for CER
    return align(list(ref.replace(" ", "")), list(hyp.replace(" ", "")))


def rate(counts: EditCounts) -> float:
    return counts.errors / counts.ref_len if counts.ref_len else float("nan")


def corpus_rate(per_utt: Sequence[EditCounts]) -> float:
    total = EditCounts(0, 0, 0, 0)
    for c in per_utt:
        total = total + c
    return rate(total)


def bootstrap_ci(per_utt: Sequence[EditCounts], n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI of the corpus error rate, resampling utterances."""
    errs = np.array([c.errors for c in per_utt], dtype=float)
    lens = np.array([c.ref_len for c in per_utt], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errs), size=(n_boot, len(errs)))
    rates = errs[idx].sum(1) / lens[idx].sum(1)
    lo, hi = np.quantile(rates, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap(a: Sequence[EditCounts], b: Sequence[EditCounts],
                     n_boot: int = 1000, seed: int = 0) -> float:
    """Share of resamples in which system ``a`` has a LOWER error rate than
    ``b`` (same utterances). ~1.0 means a is reliably better."""
    ea = np.array([c.errors for c in a], float)
    eb = np.array([c.errors for c in b], float)
    ln = np.array([c.ref_len for c in a], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ea), size=(n_boot, len(ea)))
    return float(((ea[idx].sum(1) - eb[idx].sum(1)) / ln[idx].sum(1) < 0).mean())
