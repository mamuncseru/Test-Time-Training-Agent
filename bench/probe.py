#!/usr/bin/env python3
"""Phase 0b — measure the frozen model before building any adaptation.

Three questions, in the order they have to be answered:

  (i)   Is there headroom? A cell where the frozen model is well above chance
        and well below its clean score. If none exists, the benchmark is
        unbuildable and that is the finding.
  (ii)  Does accuracy fall with *tokenizer fragmentation* or with *semantic
        damage*? Phase 0a showed the suite separates those axes; this is where
        the model says which one it cares about.
  (iii) Which scoring rule and how many demonstrations. Fixed once, here, and
        then frozen for every arm.

Evaluates on `val`. Demonstrations are drawn from `dev`, so evaluating on `dev`
would put the demos inside the eval set; `test` is not touched by this phase.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ttt import tasks as T  # noqa: E402
from ttt.analysis import accuracy, majority_rate, mean_entropy  # noqa: E402
from ttt.harness import calibration_vector, run_cell, write_jsonl  # noqa: E402
from ttt.ledger import CallLedger  # noqa: E402
from ttt.shift import corruptions as C  # noqa: E402
from ttt.shift import suite as S  # noqa: E402
from ttt.shift.datasets import BASES  # noqa: E402
from ttt.tasks import Scoring  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--bases", nargs="+", default=["ag_news", "sst2"])
    ap.add_argument("--shifts", nargs="+", default=None, help="default: all")
    ap.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=100, help="items per cell")
    ap.add_argument("--demos", type=int, default=4)
    ap.add_argument("--template", default="")
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = os.environ.get("SLURM_JOB_ID", time.strftime("%Y%m%d-%H%M%S"))
    out = Path(args.out or f"runs/probe_{args.model.split('/')[-1]}_{tag}")
    out.mkdir(parents=True, exist_ok=True)

    from ttt.backends.hf import HFHost

    t0 = time.time()
    host = HFHost(args.model, device=args.device, dtype=args.dtype, batch_size=args.batch_size)
    print(f"loaded {args.model}: {host.n_params/1e6:.1f}M params, dtype={host.dtype}, "
          f"in {time.time()-t0:.1f}s", flush=True)

    ledger = CallLedger()
    cells = S.all_cells(bases=args.bases, shifts=args.shifts, severities=tuple(args.severities))
    records, rows = [], []
    calib: dict[str, list[float]] = {}

    for i, (base, shift, sev) in enumerate(cells, 1):
        ps = T.PromptSpec(base, template=args.template, n_demos=args.demos)
        if base not in calib:
            calib[base] = calibration_vector(host, ps, ledger)

        t = time.time()
        recs = run_cell(
            host, base=base, shift=shift, severity=sev, split=args.split,
            n=args.n, ps=ps, ledger=ledger, arm="frozen",
        )
        records.extend(recs)
        row = {
            "base": base, "shift": shift, "severity": sev,
            "family": C.get(shift).family, "n": len(recs),
            "acc_sum": accuracy(recs, Scoring.SUM),
            "acc_cal": accuracy(recs, Scoring.CALIBRATED, calib[base]),
            "majority": majority_rate(recs, Scoring.SUM),
            "entropy": mean_entropy(recs),
            "tokens": sum(r.prompt_tokens for r in recs) / max(1, len(recs)),
            "secs": time.time() - t,
        }
        rows.append(row)
        print(
            f"[{i:3d}/{len(cells)}] {base:8s} {shift:13s} s{sev} "
            f"acc={row['acc_sum']:.3f} cal={row['acc_cal']:.3f} "
            f"maj={row['majority']:.2f} H={row['entropy']:.2f} "
            f"tok={row['tokens']:.0f} {row['secs']:.1f}s",
            flush=True,
        )

    meta = {
        "model": args.model, "n_params": host.n_params, "split": args.split,
        "n_per_cell": args.n, "demos": args.demos, "template": args.template or "default",
        "calibration": calib, "slurm_job": tag, "dtype": host.dtype,
    }
    write_jsonl(out / "records.jsonl", records, meta=meta)
    (out / "cells.json").write_text(json.dumps(rows, indent=2))
    ledger.to_json(out / "ledger.json")
    print(f"\nwrote {out}  ({len(records)} records, {time.time()-t0:.0f}s total)")
    print(f"forward FLOPs: {ledger.total.flops:.3e}  tokens: {ledger.total.tokens:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
