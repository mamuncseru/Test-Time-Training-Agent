# 04 · Scoring, calibration, and paired deltas

Every evaluation run logs raw per-label log-probabilities to JSONL rather than
argmax predictions. That lets `src/ttt/analysis.py` compute accuracy under
multiple scoring rules, collapse diagnostics, paired bootstrap confidence
intervals, and recovery fractions without touching a GPU again.

This tutorial runs the full analysis pipeline on CPU using `MockHost`.

## 1. Score two cells and compare them with `paired_delta`

```python
from ttt import tasks as T
from ttt.analysis import accuracy, majority_rate, mean_entropy, paired_delta, recovery
from ttt.backends.mock import MockHost
from ttt.harness import calibration_vector, run_cell
from ttt.ledger import CallLedger
from ttt.tasks import Scoring

host = MockHost(seed=0)
led = CallLedger()
ps = T.PromptSpec("ag_news", n_demos=0)
calib = calibration_vector(host, ps, led)

recs_clean = run_cell(
    host, base="ag_news", shift="none", severity=0,
    split="val", n=40, ps=ps, ledger=led, arm="frozen",
)
recs_shift = run_cell(
    host, base="ag_news", shift="leet", severity=4,
    split="val", n=40, ps=ps, ledger=led, arm="frozen",
)

print(
    f"clean  acc_sum={accuracy(recs_clean, Scoring.SUM):.3f}  "
    f"acc_cal={accuracy(recs_clean, Scoring.CALIBRATED, calib):.3f}  "
    f"maj={majority_rate(recs_clean):.2f}  H={mean_entropy(recs_clean):.2f}"
)
print(
    f"leet4  acc_sum={accuracy(recs_shift, Scoring.SUM):.3f}  "
    f"acc_cal={accuracy(recs_shift, Scoring.CALIBRATED, calib):.3f}  "
    f"maj={majority_rate(recs_shift):.2f}  H={mean_entropy(recs_shift):.2f}"
)

p = paired_delta(recs_clean, recs_shift, n_boot=2000, seed=0)
print(
    f"paired delta (leet4 - clean): {p.delta:+.3f}  "
    f"95% CI [{p.lo:+.3f}, {p.hi:+.3f}]  "
    f"fixed={p.fixed} broken={p.broken} sig={p.significant}"
)
print(
    f"recovery example (0.807 clean, 0.493 shifted, 0.620 adapted): "
    f"{recovery(0.807, 0.493, 0.620):.1%}"
)
```

Output:

```text
clean  acc_sum=0.225  acc_cal=0.225  maj=0.35  H=1.36
leet4  acc_sum=0.175  acc_cal=0.275  maj=0.35  H=1.36
paired delta (leet4 - clean): -0.050  95% CI [-0.225, +0.125]  fixed=6 broken=8 sig=False
recovery example (0.807 clean, 0.493 shifted, 0.620 adapted): 40.4%
```

!!! note "Mock numbers are plumbing only"
    `MockHost` hashes the prompt text to produce deterministic scores, so its
    accuracy sits near chance (0.25 on 4-class `ag_news`) and its entropy sits
    near $\ln(4) \approx 1.39$. No mock number ever appears in a report.

## 2. Why these five metrics travel together

- **`accuracy` (`SUM` vs. `CALIBRATED`):** `calibration_vector` scores the same
  prompt with `"N/A"` as the input to measure prompt-format prior bias.
  Subtracting it (`Scoring.CALIBRATED`) helped at 4-shot in Phase 0b, but hurt
  at 0-shot where there is no bias to remove.
- **`majority_rate`:** Detects class collapse. On a balanced 4-class cell, a
  collapsed model predicting one class 88% of the time (`ag_news/diacritic/s4`)
  is flagged and separated into `COLLAPSED`.
- **`mean_entropy`:** Detects confident-and-wrong collapse (low entropy paired
  with low accuracy), the signature failure mode of entropy-minimization TTT.
- **`paired_delta`:** Aligns records by `uid` and bootstraps per-item
  differences `(b - a)`, giving tighter confidence intervals than comparing two
  independent accuracies and exposing `fixed` vs. `broken` flips separately.
- **`recovery`:** Normalizes a gain against how much accuracy the corruption
  actually cost: recovering from 0.493 to 0.620 on a cell whose clean score is
  0.807 closes 40.4% of the corruption gap.
