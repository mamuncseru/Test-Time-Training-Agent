"""The corruption registry — a graded, deterministic distribution shift.

Every corruption is a pure function of `(text, name, severity, uid)`. The RNG
is seeded from a stable BLAKE2b hash of that tuple, never from `hash()`, which
is salted per process and would make the suite irreproducible across runs in a
way that is invisible until two runs disagree.

Severity 0 is always the identity. It is the in-domain control: whatever
test-time training does at severity 0, it must not *hurt*, and a method that
buys accuracy at severity 4 by destroying it at severity 0 has not earned
anything.

The families exist to separate mechanisms that a single averaged number would
blend into mush:

  orthographic  characters within words change; the word is still "there"
  layout        token boundaries and casing change; characters do not
  encoding      codepoints change to visually-identical ones; retokenization
                is near-total and the model may have no representation at all
  lexical       words are reordered or removed; content itself is at risk
  framing       the wrapper around the text changes; the text does not

The rate schedules below are first guesses. Phase 0b measures the frozen
model's accuracy in every cell and recalibrates them so the severity axis is
actually monotone — a severity knob that does not monotonically hurt is not a
severity knob, and every "gain vs. shift distance" claim would be built on it.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

SEVERITIES = (0, 1, 2, 3, 4)

# --------------------------------------------------------------------------
# determinism


def rng_for(uid: str, name: str, severity: int) -> random.Random:
    """A generator that depends only on its arguments.

    `hash()` is salted per interpreter process, so a suite built with it would
    silently differ between the probe run and the benchmark run.
    """
    key = f"{uid}\x00{name}\x00{severity}".encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


# --------------------------------------------------------------------------
# orthographic

_QWERTY = {
    "q": "wa", "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg", "y": "tugh",
    "u": "yihj", "i": "uojk", "o": "ipkl", "p": "ol", "a": "qwsz", "s": "awedxz",
    "d": "serfcx", "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "j": "huikmn",
    "k": "jiolm", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njk",
}

_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7", "l": "1", "g": "9"}

_VOWELS = set("aeiouAEIOU")


def _keyboard(text: str, rate: float, rng: random.Random) -> str:
    out = []
    for ch in text:
        low = ch.lower()
        if low in _QWERTY and rng.random() < rate:
            sub = rng.choice(_QWERTY[low])
            out.append(sub.upper() if ch.isupper() else sub)
        else:
            out.append(ch)
    return "".join(out)


def _transpose(text: str, rate: float, rng: random.Random) -> str:
    """Swap one adjacent character pair inside a word — the classic typo.

    Applied per word rather than per character so short words are not shredded
    at the same rate as long ones.
    """
    def fix(word: str) -> str:
        if len(word) < 3 or rng.random() >= rate:
            return word
        # Never touch the first or last character: real transpositions of the
        # word-initial letter read as a different word, not as a typo.
        i = rng.randrange(1, len(word) - 1)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]

    return "".join(fix(tok) if tok.strip() else tok for tok in re.split(r"(\s+)", text))


def _leet(text: str, rate: float, rng: random.Random) -> str:
    return "".join(
        _LEET[ch.lower()] if ch.lower() in _LEET and rng.random() < rate else ch
        for ch in text
    )


def _disemvowel(text: str, rate: float, rng: random.Random) -> str:
    """Drop interior vowels. Word-initial vowels are kept, which is what makes
    the result readable-but-alien rather than simply destroyed."""
    out = []
    prev_boundary = True
    for ch in text:
        if ch in _VOWELS and not prev_boundary and rng.random() < rate:
            pass  # dropped
        else:
            out.append(ch)
        prev_boundary = not ch.isalpha()
    return "".join(out)


# --------------------------------------------------------------------------
# layout


def _spacing(text: str, rate: float, rng: random.Random) -> str:
    """Move token boundaries: split words, and glue neighbours together.

    Both directions matter. Splitting fragments a word into subword debris;
    gluing produces a single token the model has never seen. A tokenizer-level
    shift is the cleanest case for the hypothesis that a self-supervised LM
    objective can re-normalize a *surface* distribution.
    """
    words = text.split(" ")
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        r = rng.random()
        if len(w) > 3 and r < rate / 2:
            cut = rng.randrange(1, len(w))
            out.append(w[:cut] + " " + w[cut:])
        elif i + 1 < len(words) and r < rate:
            out.append(w + words[i + 1])
            i += 1
        else:
            out.append(w)
        i += 1
    return " ".join(out)


def _case(text: str, rate: float, rng: random.Random) -> str:
    return "".join(
        (ch.upper() if ch.islower() else ch.lower()) if ch.isalpha() and rng.random() < rate else ch
        for ch in text
    )


# --------------------------------------------------------------------------
# encoding

# Latin -> visually identical Cyrillic / Greek. The rendered string is nearly
# unchanged to a human and completely different to a tokenizer.
_HOMOGLYPH = {
    "a": "а", "c": "с", "e": "е", "i": "і", "j": "ј",
    "o": "о", "p": "р", "s": "ѕ", "x": "х", "y": "у",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н",
    "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т",
    "X": "Х", "Y": "У",
}

# Combining marks: the base character is untouched, one codepoint is appended.
_COMBINING = ["́", "̈", "̂", "̌", "̧"]


def _homoglyph(text: str, rate: float, rng: random.Random) -> str:
    return "".join(
        _HOMOGLYPH[ch] if ch in _HOMOGLYPH and rng.random() < rate else ch for ch in text
    )


def _diacritic(text: str, rate: float, rng: random.Random) -> str:
    out = []
    for ch in text:
        out.append(ch)
        if ch.isalpha() and rng.random() < rate:
            out.append(rng.choice(_COMBINING))
    return unicodedata.normalize("NFC", "".join(out))


# --------------------------------------------------------------------------
# lexical


def _word_shuffle(text: str, rate: float, rng: random.Random) -> str:
    """Swap adjacent word pairs. Local, so the sentence stays recognisable and
    the shift is about word *order* rather than about destroying the sentence."""
    words = text.split()
    i = 0
    while i < len(words) - 1:
        if rng.random() < rate:
            words[i], words[i + 1] = words[i + 1], words[i]
            i += 2
        else:
            i += 1
    return " ".join(words)


def _word_dropout(text: str, rate: float, rng: random.Random) -> str:
    """Delete words outright.

    The one corruption that removes *information* rather than re-encoding it.
    It is in the suite precisely as the case no adaptation can fully repair —
    if TTT appears to recover accuracy here at high severity, that is evidence
    of a leak somewhere, not of a strong objective.
    """
    words = text.split()
    kept = [w for w in words if rng.random() >= rate]
    return " ".join(kept) if kept else (words[0] if words else text)


# --------------------------------------------------------------------------
# framing

def _sentences(t: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]


# Ordered by how much markup each frame injects, so that `template` severity is
# an *ordered* axis like every other corruption's. The first draft ordered them
# by how exotic they felt, which produced injected-character counts of
# 12 / 6 / 76 / 50 — severity 2 was a milder shift than severity 1, and every
# "gain rises with severity" plot built on it would have had a dent in it that
# looked like a finding. `tests/test_corruptions.py` now enforces the ordering.
_FRAMES: list[Callable[[str], str]] = [
    # line-split only: no new tokens, just a layout change
    lambda t: "\n".join(_sentences(t)),
    # bullets
    lambda t: "\n".join(f"- {s}" for s in _sentences(t)),
    # quoted excerpt with attribution
    lambda t: '"' + "\n".join(f"  {s}" for s in _sentences(t)) + '"\n— excerpt, source unknown',
    # full XML wrapper: the heaviest framing in the suite
    lambda t: "<doc>\n"
    + "\n".join(f'  <line n="{i}">{s}</line>' for i, s in enumerate(_sentences(t)))
    + "\n</doc>",
]


def _template(text: str, severity: int, rng: random.Random) -> str:
    """Change the wrapper, never the words.

    The negative control for "the effect is just retokenization". Characters
    inside words are untouched, so any orthographic story about why adaptation
    helps does not apply here. If test-time training helps on `homoglyph` and
    not on `template`, the finding is specifically about re-normalizing a
    surface encoding, which is sharper and more useful than "adaptation works".
    """
    if severity <= 0:
        return text
    return _FRAMES[min(severity, len(_FRAMES)) - 1](text)


# --------------------------------------------------------------------------
# registry


@dataclass(frozen=True)
class Corruption:
    name: str
    family: str
    rates: tuple[float, float, float, float, float]
    fn: Callable[[str, float, random.Random], str]
    graded_by_rate: bool = True

    def apply(self, text: str, severity: int, uid: str = "") -> str:
        if severity == 0:
            return text
        if severity not in SEVERITIES:
            raise ValueError(f"severity {severity} not in {SEVERITIES}")
        rng = rng_for(uid, self.name, severity)
        if self.graded_by_rate:
            return self.fn(text, self.rates[severity], rng)
        return self.fn(text, severity, rng)  # type: ignore[arg-type]


_REG: dict[str, Corruption] = {}


def _reg(c: Corruption) -> Corruption:
    _REG[c.name] = c
    return c


_reg(Corruption("keyboard", "orthographic", (0.0, 0.04, 0.09, 0.16, 0.25), _keyboard))
_reg(Corruption("transpose", "orthographic", (0.0, 0.10, 0.22, 0.40, 0.60), _transpose))
_reg(Corruption("leet", "orthographic", (0.0, 0.10, 0.25, 0.45, 0.70), _leet))
_reg(Corruption("disemvowel", "orthographic", (0.0, 0.15, 0.35, 0.60, 0.90), _disemvowel))
_reg(Corruption("spacing", "layout", (0.0, 0.05, 0.12, 0.22, 0.35), _spacing))
_reg(Corruption("case", "layout", (0.0, 0.10, 0.25, 0.45, 0.70), _case))
_reg(Corruption("homoglyph", "encoding", (0.0, 0.08, 0.20, 0.40, 0.65), _homoglyph))
_reg(Corruption("diacritic", "encoding", (0.0, 0.10, 0.25, 0.45, 0.70), _diacritic))
_reg(Corruption("word_shuffle", "lexical", (0.0, 0.10, 0.25, 0.45, 0.70), _word_shuffle))
_reg(Corruption("word_dropout", "lexical", (0.0, 0.05, 0.12, 0.20, 0.30), _word_dropout))
_reg(Corruption("template", "framing", (0.0, 1.0, 2.0, 3.0, 4.0), _template, graded_by_rate=False))

# "none" is a first-class member so that clean text is a cell in the suite
# rather than a special case scattered through the harness.
_reg(Corruption("none", "control", (0.0,) * 5, lambda t, r, g: t))


def get(name: str) -> Corruption:
    if name not in _REG:
        raise KeyError(f"unknown corruption {name!r}; have {sorted(_REG)}")
    return _REG[name]


def names() -> list[str]:
    return sorted(_REG)


def families() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for c in _REG.values():
        out.setdefault(c.family, []).append(c.name)
    return {k: sorted(v) for k, v in sorted(out.items())}


def apply(name: str, text: str, severity: int, uid: str = "") -> str:
    return get(name).apply(text, severity, uid)
