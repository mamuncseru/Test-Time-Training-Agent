# End-to-End Guide

The benchmark is built in staged phases so that every assumption — shift
monotonicity, frozen headroom, operating point, and bit-exact weight reversion —
is measured before any adaptation objective is evaluated.

```mermaid
flowchart LR
  A["Shift Suite<br/>Phase 0a"] --> B["bench/probe.py<br/>Phase 0b frozen probe"]
  B --> C["bench/sweep.sh<br/>demos &amp; template sweep"]
  C --> D["operating_point.py<br/>16 headroom · 8 control · 4 collapsed"]
  D --> E["bench/verify_runtime.py<br/>Phase 1 LoRA &amp; revert check"]
  E -.-> F["Objectives &amp; Guardrails<br/>Phases 2–3, planned"]
  F -.-> G["Matched Baselines &amp; Test<br/>Phases 4–6, planned"]
```

| Stage | Entry point | Outputs | Status / Needs |
| --- | --- | --- | --- |
| Shift suite &amp; contract tests | `pytest` | 67 passed, 1 skipped | ✅ Done · CPU, ~4 s |
| Frozen 90-cell probe | `bench/probe.py --demos 0 --n 150` | `runs/probe_*/{records.jsonl,cells.json,ledger.json}` | ✅ Done · 1× A40, ~56 s |
| Demo &amp; template sweep | `bench/sweep.sh` | `runs/sweep_*/{records.jsonl,cells.json,ledger.json}` | ✅ Done · 1× A40 |
| Operating point lock-in | `src/ttt/operating_point.py` | `HEADROOM`, `CONTROLS`, `COLLAPSED`, `N_DEMOS=0` | ✅ Done · committed in code |
| Real-weight revert &amp; 4NT check | `bench/verify_runtime.py` | Pass/fail gate + cost printout | ✅ Done · 1× A40, seconds |
| Adaptation objectives + oracle | `src/ttt/adapt/objectives/` | 5 self-supervised objectives + ceiling | ⏳ Planned (Phase 2) |
| Stability sweeps &amp; guardrails | `src/ttt/adapt/guardrails.py` | LR × steps boundary, collapse checks | ⏳ Planned (Phase 3) |
| Compute-matched frozen &amp; test | `src/ttt/cli.py`, `report.py` | Paired CIs, gain-vs-cost curves | ⏳ Planned (Phases 4–6) |

Run outputs under `runs/*/` are git-ignored so large JSONL logs stay out of the
repository; the verified summary tables are recorded in `ROADMAP.md`,
`src/ttt/operating_point.py`, and [Results](results.md).

---

## 1. Validate the suite and contracts on CPU

```bash
pytest
```

Every structural property the benchmark relies on is tested here:

- All four splits (`pool`, `dev`, `val`, `test`) are disjoint, with `pool`
  carved first so resizing `dev` cannot leak items into or out of the unlabeled
  adaptation pool.
- Every corruption is deterministic from `(uid, name, severity)` via BLAKE2b
  (never Python's salted `hash()`) and monotonically increases edit distance
  across severities `1..4`.
- `UnlabeledItem` drops both `label` and `clean_text`.
- `CallLedger` separates forward, activation-gradient, and weight-gradient FLOPs
  and divides per-token metrics by `tokens_fwd`.

## 2. Measure the frozen model across all 90 cells (Phase 0b)

Before building any adaptation code, measure the frozen model on `val`:

```bash
python bench/probe.py --model Qwen/Qwen2.5-0.5B --demos 0 --n 150
python bench/probe.py --model Qwen/Qwen2.5-1.5B-Instruct --demos 0 --n 150
```

`bench/probe.py` scores every `(base × shift × severity)` cell using raw label
log-probabilities (one forward pass per prompt) and saves every per-item vector
to `records.jsonl`. Because raw log-probabilities are stored rather than argmax
predictions, `Scoring.SUM` and `Scoring.CALIBRATED` can be compared offline
without re-running the GPU.

## 3. Sweep demonstrations and templates

To check how many demonstrations to include and which template to use,
`bench/sweep.sh` runs `bench/probe.py` over a representative 14-cell slice
(`ag_news` and `sst2`, shifts `leet`, `diacritic`, `word_shuffle`, severities 2
and 4 plus clean, `n=100`) for `demos ∈ {0, 2, 4, 8, 16}` and templates
`{topic, section, terse}`.

This sweep moved the operating point from 4-shot to **0-shot** (`N_DEMOS = 0`,
`SCORING = Scoring.SUM`), because 0-shot beat every k-shot setting on 7/14 cells
and was 3.9× cheaper. The resulting cell partition is encoded directly in
`src/ttt/operating_point.py`:

- **`HEADROOM`** (16 cells): frozen accuracy ≥ chance + 0.10, ≤ clean − 0.15,
  and majority class < 0.70.
- **`CONTROLS`** (8 cells): clean controls and low-fragmentation shifts
  (`word_shuffle`, `spacing`, `template`) that adaptation must not damage.
- **`COLLAPSED`** (4 cells): cells where the frozen model has already collapsed
  onto a single class (majority ≥ 0.70), reported separately.

## 4. Verify the adaptation runtime on real weights (Phase 1)

```bash
python bench/verify_runtime.py
```

`HFHost` pins TF32 off (`allow_tf32 = False`), snapshots all trainable tensors
before any gradient step, creates a fresh `AdamW` optimizer per item, and wraps
each adaptation in a saved/restored PyTorch + CUDA RNG state. `verify_runtime.py`
tests all of these on an A40 and fails with a non-zero exit code if any check
breaks.

On a Slurm cluster, `bench/probe.sh` wraps both scripts:

```bash
sbatch bench/probe.sh --model Qwen/Qwen2.5-0.5B --demos 0 --n 150
TTT_SCRIPT=bench/verify_runtime.py sbatch bench/probe.sh
```

See the [cluster guide](guides/cluster.md) for site-specific Slurm and offline
cache details.

## 5. Upcoming phases (Phases 2–6)

Once the five self-supervised objectives and label oracle land in
`src/ttt/adapt/objectives/`, the evaluation loop will run frozen and adapted
arms **interleaved** on the identical item sequence, checking `verify_revert()`
after every item and reporting paired per-item bootstrap CIs (`analysis.paired_delta`)
alongside FLOPs and wall-clock overhead from `CallLedger`.
