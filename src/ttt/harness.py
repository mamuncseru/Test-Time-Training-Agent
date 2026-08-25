"""The evaluation loop: run a cell, log raw scores, never decide anything.

Every record carries the **raw** per-label log-probability vector rather than a
prediction. Accuracy under `sum` / `mean` / `calibrated` is then a pure function
of the log file, so the scoring rule can be chosen — and changed — without
re-running a single forward pass. On a benchmark whose headline is a few points
wide, being able to re-derive every number from one run is what makes the
choices auditable instead of buried.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .backends.base import LabelScores, ModelHost
from .ledger import CallLedger
from .shift import suite as S
from .shift.base import Item
from .tasks import Prompt, PromptSpec, build, calibration_prompt


@dataclass(frozen=True)
class Record:
    uid: str
    base: str
    shift: str
    severity: int
    arm: str  # "frozen" | "ttt" | "matched" | "oracle"
    label: int
    logprob: list[float]
    entropy: float
    prompt_tokens: int
    n_demos: int
    template: str

    @property
    def pred_sum(self) -> int:
        return max(range(len(self.logprob)), key=self.logprob.__getitem__)


def score_items(
    host: ModelHost,
    items: Sequence[Item],
    ps: PromptSpec,
    ledger: CallLedger,
    *,
    tag: str,
) -> list[LabelScores]:
    return host.score([build(it, ps) for it in items], ledger=ledger, tag=tag)


def run_cell(
    host: ModelHost,
    *,
    base: str,
    shift: str,
    severity: int,
    split: str,
    n: int,
    ps: PromptSpec,
    ledger: CallLedger,
    arm: str = "frozen",
    tag: str | None = None,
) -> list[Record]:
    items = S.cell(base, shift, severity, split, n=n)
    scores = score_items(host, items, ps, ledger, tag=tag or f"{arm}.answer")
    return [
        Record(
            uid=it.uid,
            base=base,
            shift=shift,
            severity=severity,
            arm=arm,
            label=it.label,
            logprob=list(sc.logprob),
            entropy=sc.entropy,
            prompt_tokens=sc.prompt_tokens,
            n_demos=ps.n_demos,
            template=ps.template or "default",
        )
        for it, sc in zip(items, scores)
    ]


def calibration_vector(
    host: ModelHost, ps: PromptSpec, ledger: CallLedger, *, tag: str = "calib"
) -> list[float]:
    """What the model predicts for a content-free input.

    The prompt format's own prior. Subtracting it separates format bias from
    anything adaptation did — two effects that move the same numbers and must
    not be confusable.
    """
    p: Prompt = calibration_prompt(ps)
    return list(host.score([p], ledger=ledger, tag=tag)[0].logprob)


def write_jsonl(path: str | Path, records: Iterable[Record], *, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        if meta is not None:
            fh.write(json.dumps({"__meta__": meta}) + "\n")
        for r in records:
            fh.write(json.dumps(asdict(r)) + "\n")


def read_jsonl(path: str | Path) -> tuple[list[Record], dict]:
    meta: dict = {}
    out: list[Record] = []
    with Path(path).open() as fh:
        for line in fh:
            d = json.loads(line)
            if "__meta__" in d:
                meta = d["__meta__"]
                continue
            out.append(Record(**d))
    return out, meta
