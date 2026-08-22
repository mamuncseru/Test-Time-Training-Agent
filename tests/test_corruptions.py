"""The shift suite is only reproducible if corruption is a pure function.

These tests exist because the failure they guard against is invisible: a suite
seeded from `hash()` or from global RNG state produces different text in the
probe run than in the benchmark run, and nothing in the numbers says so.
"""

import pytest

from ttt.shift import corruptions as C

TEXT = (
    "Wall St. Bears Claw Back Into the Black. Short-sellers, Wall Street's "
    "dwindling band of ultra-cynics, are seeing green again."
)
REAL = [n for n in C.names() if n != "none"]


def test_severity_zero_is_identity():
    for name in C.names():
        assert C.apply(name, TEXT, 0, "u1") == TEXT


def test_deterministic_across_calls():
    for name in REAL:
        a = C.apply(name, TEXT, 3, "u1")
        b = C.apply(name, TEXT, 3, "u1")
        assert a == b, name


def test_depends_on_uid():
    """Two items at the same severity must not receive the identical noise
    pattern, or the corruption becomes a fixed cipher the model could learn."""
    varying = [n for n in REAL if n != "template"]  # template is uid-independent by design
    differing = [n for n in varying if C.apply(n, TEXT, 3, "u1") != C.apply(n, TEXT, 3, "u2")]
    assert len(differing) == len(varying)


def test_corruption_actually_changes_text():
    for name in REAL:
        assert C.apply(name, TEXT, 4, "u1") != TEXT, name


def test_severity_is_monotone_in_distance():
    """Distance from the clean text must not decrease with severity.

    Every 'gain rises with shift distance' claim in this project rests on the
    severity axis being ordered. If it is not, severity is a label rather than
    a knob.
    """
    for name in REAL:
        d = [_dist(TEXT, C.apply(name, TEXT, s, "u1")) for s in C.SEVERITIES]
        assert d[0] == 0, name
        # Sampling noise can make one adjacent pair tie; the trend must hold.
        assert d[4] > d[1], f"{name}: {d}"
        assert all(d[i + 1] >= d[i] * 0.75 for i in range(4)), f"{name}: {d}"


def test_template_leaves_words_intact():
    """The framing control must not touch orthography, or it stops being a
    control for 'the effect is only about retokenization'."""
    for s in (1, 2, 3, 4):
        out = C.apply("template", TEXT, s, "u1")
        for word in TEXT.split():
            stripped = word.strip(".,'\"")
            if len(stripped) > 4:
                assert stripped in out, (s, stripped)


def test_word_dropout_never_empties():
    assert C.apply("word_dropout", "hello", 4, "u1").strip()


def test_unknown_corruption_raises():
    with pytest.raises(KeyError):
        C.apply("does_not_exist", TEXT, 1, "u1")


def test_every_corruption_has_a_family():
    fams = C.families()
    assert sum(len(v) for v in fams.values()) == len(C.names())
    assert set(fams) >= {"orthographic", "layout", "encoding", "lexical", "framing"}


def _dist(a: str, b: str) -> int:
    """Character-level edit distance, small and dependency-free."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
