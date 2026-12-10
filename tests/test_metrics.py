import pytest

from mnnotes.metrics import (EditCounts, bootstrap_ci, char_counts, corpus_rate,
                             paired_bootstrap, rate, word_counts)
from mnnotes.text import cyrillic_share, normalize


def test_identical_is_zero():
    c = word_counts("би хуралд орно", "би хуралд орно")
    assert c == EditCounts(0, 0, 0, 3)


@pytest.mark.parametrize("ref,hyp,expected", [
    ("a b c", "a x c", (1, 0, 0)),      # substitution
    ("a b c", "a c", (0, 1, 0)),        # deletion
    ("a b c", "a b c d", (0, 0, 1)),    # insertion
    ("a b c d", "x a b c", (0, 1, 1)),  # shift = 1 ins + 1 del, cost 2
    ("", "a b", (0, 0, 2)),
    ("a b", "", (0, 2, 0)),
])
def test_alignment_counts(ref, hyp, expected):
    c = word_counts(ref, hyp)
    assert (c.sub, c.dele, c.ins) == expected


def test_minimum_cost_matches_reference_levenshtein():
    import random

    def lev(a, b):
        d = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, d[0] = d[0], i
            for j, y in enumerate(b, 1):
                prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
        return d[-1]

    rng = random.Random(0)
    for _ in range(300):
        a = [rng.choice("abc") for _ in range(rng.randint(0, 7))]
        b = [rng.choice("abc") for _ in range(rng.randint(0, 7))]
        assert word_counts(" ".join(a), " ".join(b)).errors == lev(a, b)


def test_corpus_rate_is_length_weighted_not_mean_of_rates():
    short = word_counts("a", "b")              # 1/1
    long = word_counts("a b c d e f g h i j", "a b c d e f g h i j")  # 0/10
    assert corpus_rate([short, long]) == pytest.approx(1 / 11)


def test_cer_ignores_spaces():
    assert char_counts("ab cd", "abcd").errors == 0
    assert rate(char_counts("абв", "абг")) == pytest.approx(1 / 3)


def test_normalize_mongolian():
    assert normalize("Сайн байна уу? Би, ӨНӨӨДӨР — ирнэ!") == "сайн байна уу би өнөөдөр ирнэ"
    assert normalize("Ёс") == "ес"


def test_cyrillic_share():
    assert cyrillic_share("сайн байна") == 1.0
    assert cyrillic_share("sain baina") == 0.0
    assert cyrillic_share("123") == 0.0


def test_bootstrap_ci_contains_point_and_paired_direction():
    good = [word_counts("a b c d", "a b c d")] * 30 + [word_counts("a b", "a x")] * 5
    bad = [word_counts("a b c d", "a x c y")] * 30 + [word_counts("a b", "x x")] * 5
    lo, hi = bootstrap_ci(good)
    assert lo <= corpus_rate(good) <= hi
    assert paired_bootstrap(good, bad) > 0.99
    assert paired_bootstrap(bad, good) < 0.01
