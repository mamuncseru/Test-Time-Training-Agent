"""Cells, splits, and the unlabeled adaptation pool.

A *cell* is one (base × shift × severity) combination — the unit every number
in this project is reported at. Averaging across severities is what would hide
the finding, so the suite never produces a cross-severity aggregate; the
analysis has to ask for one explicitly.

The split policy is fixed here and nowhere else:

    permute the base pool with SPLIT_SEED, then carve, in this order:
      pool | dev | val | test

`pool` comes first so that growing `dev` later cannot silently move items into
or out of the unlabeled pool and change what the retrieval objective can see.
The four ranges are disjoint by construction, which is what lets the retrieval
objective train on `pool` without any chance of touching an item it will later
be evaluated on.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from . import corruptions as C
from .base import Item, UnlabeledItem
from .datasets import BASES, load_raw, spec

SPLIT_SEED = 17
SPLITS = ("pool", "dev", "val", "test")


@dataclass(frozen=True)
class SplitSizes:
    pool: int
    dev: int
    val: int
    test: int


SIZES: dict[str, SplitSizes] = {
    # 7600 available; 6100 used, the remainder left as headroom so a later
    # split resize does not have to renumber the existing ones.
    "ag_news": SplitSizes(pool=1500, dev=600, val=1500, test=2500),
    # 872 available; all of it used. Small, so sst2 is the secondary base.
    "sst2": SplitSizes(pool=150, dev=100, val=250, test=372),
}


def _permutation(base: str) -> list[int]:
    n = len(load_raw(base))
    idx = list(range(n))
    random.Random(SPLIT_SEED).shuffle(idx)
    return idx


def split_indices(base: str, split: str) -> list[int]:
    if split not in SPLITS:
        raise KeyError(f"unknown split {split!r}; have {SPLITS}")
    sizes = SIZES[base]
    idx = _permutation(base)
    start = 0
    for name in SPLITS:
        n = getattr(sizes, name)
        if name == split:
            return idx[start : start + n]
        start += n
    raise AssertionError("unreachable")


def _uid(base: str, i: int) -> str:
    return f"{base}:{i}"


def clean_items(base: str, split: str) -> list[Item]:
    """The split as uncorrupted items (severity 0)."""
    rows = load_raw(base)
    s = spec(base)
    return [
        Item(
            uid=_uid(base, i),
            text=rows[i][0],
            label=rows[i][1],
            label_names=s.label_names,
            base=base,
            shift="none",
            severity=0,
            clean_text=rows[i][0],
        )
        for i in split_indices(base, split)
    ]


def corrupt(item: Item, shift: str, severity: int) -> Item:
    """Apply a shift to one item, keeping the clean text for diagnostics."""
    text = C.apply(shift, item.clean_text, severity, item.uid)
    return Item(
        uid=item.uid,
        text=text,
        label=item.label,
        label_names=item.label_names,
        base=item.base,
        shift=shift,
        severity=severity,
        clean_text=item.clean_text,
    )


def _balanced(items: list[Item], n: int, seed: int) -> list[Item]:
    """Take `n` items with classes as equal as the pool allows.

    Class balance is fixed rather than left to the draw because accuracy on an
    imbalanced cell rewards a model that has collapsed onto the majority class
    — which is the exact failure mode entropy-minimization TTT is prone to.
    A benchmark that pays for collapse cannot be used to detect it.
    """
    if n >= len(items):
        return list(items)
    rng = random.Random(seed)
    by_class: dict[int, list[Item]] = {}
    for it in items:
        by_class.setdefault(it.label, []).append(it)
    for v in by_class.values():
        rng.shuffle(v)
    classes = sorted(by_class)
    out: list[Item] = []
    k = 0
    while len(out) < n:
        progressed = False
        for c in classes:
            if k < len(by_class[c]) and len(out) < n:
                out.append(by_class[c][k])
                progressed = True
        if not progressed:
            break
        k += 1
    out.sort(key=lambda it: it.uid)
    return out


def cell(
    base: str, shift: str, severity: int, split: str, n: int | None = None, *, seed: int = 0
) -> list[Item]:
    """The evaluation items for one (base × shift × severity) cell.

    The same `n` and `seed` always select the same underlying items regardless
    of `shift` and `severity`, so a severity curve is measured on one fixed set
    of documents rather than on a fresh draw per point. Without that, the
    severity axis would carry sampling noise that looks exactly like an effect.
    """
    items = clean_items(base, split)
    if n is not None:
        items = _balanced(items, n, seed)
    return [corrupt(it, shift, severity) for it in items]


def unlabeled_pool(
    base: str, shift: str, severity: int, n: int | None = None
) -> list[UnlabeledItem]:
    """Shifted, unlabeled text disjoint from dev/val/test.

    This is what the retrieval objective adapts on, and what a deployment would
    plausibly have: text from the shifted distribution, with no annotations.
    """
    items = clean_items(base, "pool")
    if n is not None:
        items = items[:n]
    return [corrupt(it, shift, severity).unlabeled() for it in items]


def all_cells(
    bases: list[str] | None = None,
    shifts: list[str] | None = None,
    severities: tuple[int, ...] = C.SEVERITIES,
) -> list[tuple[str, str, int]]:
    """Every cell in the suite, with the degenerate ones removed.

    Severity 0 is identical for every shift, so it is emitted once as
    ("none", 0) per base rather than once per corruption — otherwise the clean
    control would be counted eleven times and would dominate any average.
    """
    bases = bases or sorted(BASES)
    shifts = shifts or [n for n in C.names() if n != "none"]
    out: list[tuple[str, str, int]] = []
    for b in bases:
        out.append((b, "none", 0))
        for s in shifts:
            for sev in severities:
                if sev == 0:
                    continue
                out.append((b, s, sev))
    return out
