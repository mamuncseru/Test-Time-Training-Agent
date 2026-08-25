"""Turning raw score vectors into the numbers the roadmap promises.

Nothing in here touches a model. Everything is a pure function of the JSONL a
run produced, so a scoring rule, a calibration choice, or a confidence interval
can be revised without spending GPU time — and so the same run can be reported
under every rule rather than under the first one that looked good.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from .harness import Record
from .tasks import Scoring


def predict(r: Record, scoring: Scoring = Scoring.SUM, calib: Sequence[float] | None = None) -> int:
    lp = list(r.logprob)
    if scoring is Scoring.CALIBRATED:
        if calib is None:
            raise ValueError("Scoring.CALIBRATED needs a calibration vector")
        lp = [a - b for a, b in zip(lp, calib)]
    # MEAN would divide by continuation length; with single-token verbalizers
    # every length is 1, so it coincides with SUM. Kept explicit rather than
    # silently aliased, because a multi-token verbalizer would break that.
    return max(range(len(lp)), key=lp.__getitem__)


def accuracy(
    records: Sequence[Record], scoring: Scoring = Scoring.SUM, calib: Sequence[float] | None = None
) -> float:
    if not records:
        return float("nan")
    return sum(predict(r, scoring, calib) == r.label for r in records) / len(records)


def by_cell(records: Sequence[Record]) -> dict[tuple[str, str, int], list[Record]]:
    out: dict[tuple[str, str, int], list[Record]] = defaultdict(list)
    for r in records:
        out[(r.base, r.shift, r.severity)].append(r)
    return dict(out)


def mean_entropy(records: Sequence[Record]) -> float:
    return sum(r.entropy for r in records) / len(records) if records else float("nan")


def majority_rate(records: Sequence[Record], scoring: Scoring = Scoring.SUM,
                  calib: Sequence[float] | None = None) -> float:
    """Fraction of items assigned to the single most-predicted class.

    The collapse detector. A model that has fallen onto one class can post a
    respectable accuracy on a balanced cell while having stopped discriminating
    entirely, and accuracy alone will not say so.
    """
    if not records:
        return float("nan")
    counts: dict[int, int] = defaultdict(int)
    for r in records:
        counts[predict(r, scoring, calib)] += 1
    return max(counts.values()) / len(records)


# -- paired comparison ------------------------------------------------------


@dataclass(frozen=True)
class Paired:
    n: int
    acc_a: float
    acc_b: float
    delta: float
    fixed: int  # b right where a was wrong
    broken: int  # b wrong where a was right
    lo: float
    hi: float

    @property
    def significant(self) -> bool:
        return self.lo > 0 or self.hi < 0


def paired_delta(
    a: Sequence[Record],
    b: Sequence[Record],
    *,
    scoring: Scoring = Scoring.SUM,
    calib: Sequence[float] | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Paired:
    """Bootstrap CI on the *paired* per-item delta (b minus a).

    Paired, because both arms see identical items in identical order: the
    difference of two independent accuracies has far wider error bars than the
    mean of the per-item differences, and on an effect this size that gap is
    the difference between a reportable result and a shrug.

    `fixed` and `broken` are reported separately because a +2 point net gain
    that is +9/−7 is a different method from one that is +2/−0, and the net
    number cannot tell them apart.
    """
    ma = {r.uid: r for r in a}
    mb = {r.uid: r for r in b}
    uids = sorted(set(ma) & set(mb))
    if not uids:
        raise ValueError("no shared items between the two arms")

    ca = [predict(ma[u], scoring, calib) == ma[u].label for u in uids]
    cb = [predict(mb[u], scoring, calib) == mb[u].label for u in uids]
    d = [int(y) - int(x) for x, y in zip(ca, cb)]

    rng = random.Random(seed)
    n = len(d)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot)]

    return Paired(
        n=n,
        acc_a=sum(ca) / n,
        acc_b=sum(cb) / n,
        delta=sum(d) / n,
        fixed=sum(1 for x, y in zip(ca, cb) if y and not x),
        broken=sum(1 for x, y in zip(ca, cb) if x and not y),
        lo=lo,
        hi=hi,
    )


def chance(n_classes: int) -> float:
    return 1.0 / n_classes


def recovery(clean_acc: float, shifted_acc: float, ttt_acc: float) -> float:
    """Fraction of the corruption-induced gap that adaptation closed.

    "+3.1 points" is uninterpretable on its own; "recovered 40% of what the
    corruption cost" is the number a reader can actually use. Undefined when
    the corruption cost nothing, which is the honest answer there.
    """
    gap = clean_acc - shifted_acc
    return float("nan") if abs(gap) < 1e-9 else (ttt_acc - shifted_acc) / gap
