"""CallLedger — the single source of truth for compute spent.

No component reports its own cost. Every forward pass, backward pass and
optimizer step is charged here by the host that actually ran it, and every
comparison in this project is read off this ledger rather than off a
component's own accounting.

The FLOP model is the standard one, with the three terms kept separate because
LoRA changes only one of them:

    forward   : 2 * N_total     * T
    backward  : 2 * N_total     * T   (activation gradients)
              + 2 * N_trainable * T   (weight gradients)

Full fine-tuning has N_trainable == N_total, giving the familiar 6NT per step.
LoRA drives the weight-gradient term to nearly zero but leaves the activation-
gradient term untouched, because gradients still have to flow back through
every frozen layer to reach the adapters. A LoRA step therefore costs about
4NT, not 2NT and certainly not (2r/d)NT.

Getting that wrong would make test-time training look about twice as cheap as
it is, which is exactly the number this project exists to report honestly.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from typing import Iterator

# FLOPs per parameter per token, for one pass over the network.
_FLOPS_PER_PARAM_TOKEN = 2.0


@dataclass(frozen=True)
class Entry:
    """One charged unit of work."""

    kind: str  # "forward" | "backward" | "optim"
    tag: str  # which arm paid for it, e.g. "frozen" / "ttt.adapt" / "ttt.answer"
    model: str
    tokens: int
    flops: float
    wall_s: float
    # Split out so the LoRA accounting can be audited rather than trusted.
    flops_forward: float = 0.0
    flops_act_grad: float = 0.0
    flops_weight_grad: float = 0.0
    meta: dict = field(default_factory=dict)


@dataclass
class Totals:
    entries: int = 0
    # Token-passes: a training step charges the same tokens twice, once to the
    # forward and once to the backward. That is the honest count of work, but it
    # is the wrong denominator for "FLOPs per token" — dividing by it makes a
    # 4NT LoRA step read as 2NT. `tokens_fwd` counts each token once and is what
    # every per-token figure in this project divides by.
    tokens: int = 0
    tokens_fwd: int = 0
    flops: float = 0.0
    wall_s: float = 0.0
    flops_forward: float = 0.0
    flops_act_grad: float = 0.0
    flops_weight_grad: float = 0.0

    def add(self, e: Entry) -> None:
        self.entries += 1
        self.tokens += e.tokens
        if e.kind == "forward":
            self.tokens_fwd += e.tokens
        self.flops += e.flops
        self.wall_s += e.wall_s
        self.flops_forward += e.flops_forward
        self.flops_act_grad += e.flops_act_grad
        self.flops_weight_grad += e.flops_weight_grad


class CallLedger:
    """Records every unit of compute, tagged by the arm that spent it.

    `tag` is the axis every comparison is made along. The convention used
    throughout is `<arm>.<phase>`, e.g. `frozen.answer`, `ttt.adapt`,
    `ttt.answer`, `matched.answer` — so the cost of adaptation can be separated
    from the cost of the answer it enables.
    """

    def __init__(self, *, keep_entries: bool = True) -> None:
        self.entries: list[Entry] = []
        self._keep = keep_entries
        self._by_tag: dict[str, Totals] = defaultdict(Totals)
        self._by_kind: dict[str, Totals] = defaultdict(Totals)
        self._total = Totals()

    # -- charging -------------------------------------------------------

    def forward(
        self,
        *,
        tag: str,
        model: str,
        n_params: int,
        tokens: int,
        wall_s: float = 0.0,
        **meta,
    ) -> Entry:
        """Charge one forward pass over `tokens` tokens."""
        f = _FLOPS_PER_PARAM_TOKEN * n_params * tokens
        return self._charge(
            Entry(
                kind="forward",
                tag=tag,
                model=model,
                tokens=tokens,
                flops=f,
                wall_s=wall_s,
                flops_forward=f,
                meta=meta,
            )
        )

    def backward(
        self,
        *,
        tag: str,
        model: str,
        n_params: int,
        n_trainable: int,
        tokens: int,
        wall_s: float = 0.0,
        **meta,
    ) -> Entry:
        """Charge the backward pass alone (the forward is charged separately).

        Both terms are recorded. `n_trainable` is what LoRA shrinks; `n_params`
        is what it does not.
        """
        act = _FLOPS_PER_PARAM_TOKEN * n_params * tokens
        wgt = _FLOPS_PER_PARAM_TOKEN * n_trainable * tokens
        return self._charge(
            Entry(
                kind="backward",
                tag=tag,
                model=model,
                tokens=tokens,
                flops=act + wgt,
                wall_s=wall_s,
                flops_act_grad=act,
                flops_weight_grad=wgt,
                meta=meta,
            )
        )

    def optim(
        self, *, tag: str, model: str, n_trainable: int, wall_s: float = 0.0, **meta
    ) -> Entry:
        """Charge one optimizer update.

        Adam is a handful of elementwise ops per trainable parameter and does
        not scale with tokens. It is negligible against 4NT but is recorded
        rather than dropped, because "negligible" should be visible in the
        numbers instead of asserted in a comment.
        """
        return self._charge(
            Entry(
                kind="optim",
                tag=tag,
                model=model,
                tokens=0,
                flops=float(_ADAM_FLOPS_PER_PARAM * n_trainable),
                wall_s=wall_s,
                meta=meta,
            )
        )

    def _charge(self, e: Entry) -> Entry:
        if self._keep:
            self.entries.append(e)
        self._by_tag[e.tag].add(e)
        self._by_kind[e.kind].add(e)
        self._total.add(e)
        return e

    # -- timing ---------------------------------------------------------

    @contextmanager
    def timed(self) -> Iterator[list]:
        """`with ledger.timed() as t: ...` then pass `t[0]` as `wall_s`.

        Deliberately a one-element list rather than a float, so the elapsed
        time is readable after the block closes.
        """
        box: list = [0.0]
        start = time.perf_counter()
        try:
            yield box
        finally:
            box[0] = time.perf_counter() - start

    # -- reading --------------------------------------------------------

    @property
    def total(self) -> Totals:
        return self._total

    def by_tag(self, tag: str) -> Totals:
        return self._by_tag.get(tag, Totals())

    def by_kind(self, kind: str) -> Totals:
        return self._by_kind.get(kind, Totals())

    def tags(self) -> list[str]:
        return sorted(self._by_tag)

    def tags_with_prefix(self, prefix: str) -> Totals:
        """Aggregate every tag starting with `prefix` (e.g. all of `ttt.`)."""
        out = Totals()
        for tag, t in self._by_tag.items():
            if tag == prefix or tag.startswith(prefix + "."):
                out.entries += t.entries
                out.tokens += t.tokens
                out.tokens_fwd += t.tokens_fwd
                out.flops += t.flops
                out.wall_s += t.wall_s
                out.flops_forward += t.flops_forward
                out.flops_act_grad += t.flops_act_grad
                out.flops_weight_grad += t.flops_weight_grad
        return out

    def summary(self) -> dict:
        return {
            "total": asdict(self._total),
            "by_tag": {k: asdict(v) for k, v in sorted(self._by_tag.items())},
            "by_kind": {k: asdict(v) for k, v in sorted(self._by_kind.items())},
        }

    def to_json(self, path) -> None:
        with open(path, "w") as fh:
            json.dump(self.summary(), fh, indent=2)

    def reset(self) -> None:
        self.entries.clear()
        self._by_tag.clear()
        self._by_kind.clear()
        self._total = Totals()


# Adam: ~10 elementwise FLOPs per parameter per update (two moment updates,
# bias corrections, the sqrt, the divide, the weight update). The exact
# constant does not matter at this scale; that it is counted at all does.
_ADAM_FLOPS_PER_PARAM = 10
