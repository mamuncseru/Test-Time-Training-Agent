# Test-Time Training Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-db2777)](https://mamuncseru.github.io/Test-Time-Training-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

Take a small open-weights language model (`Qwen2.5-0.5B`), and at inference
time — after the test input has arrived and before the answer is produced —
build a self-supervised objective out of the input alone, take a handful of
LoRA gradient steps on it, answer, and revert the weights **bit-exact**.
Benchmark that against the same model frozen across a 90-cell graded
distribution-shift suite, and report accuracy gain **against honest 4NT FLOPs**.

📖 **Documentation:** <https://mamuncseru.github.io/Test-Time-Training-Agent/>

## The question

> Is a gradient step at test time worth more than the same FLOPs spent on
> inference — and does the answer depend on how far the input has drifted from
> the training distribution?

A single shifted test set can only answer "did it help". This repo builds a
**90-cell graded shift suite** (2 base datasets × [1 clean control + 11
deterministic corruptions × 4 severities]) whose corruptions separate
**tokenizer fragmentation** from **semantic damage**, so adaptation can be
measured along an ordered severity axis.

## Headline findings so far

Phases 0a, 0b, and 1 are complete and verified on an NVIDIA A40. The Phase 2
adaptation objectives and Phase 5 full TTT benchmark have **not** been run yet;
the numbers below are the frozen probe and runtime verification that lock in the
operating point and cost model.

| Finding (Phase 0b / Phase 1, `Qwen2.5-0.5B` on A40) | Measured |
| --- | --- |
| Degradation vs. tokenizer fragmentation (Spearman ρ, s4) | **+0.76** (`ag_news`) / **+0.83** (`sst2`), vs. +0.59 / +0.45 for edit distance |
| Operating point from demo sweep (0 vs. 2/4/8/16-shot) | **0-shot** wins 7/14 cells (0.720 mean acc, 9.7e10 FLOPs/item, **3.9× cheaper**) |
| Headroom cells selected (`>= chance + 0.10`, `<= clean - 0.15`, maj `< 0.70`) | **16 cells** (plus 8 controls and 4 collapsed cells tracked separately) |
| LoRA r=8 trainable fraction | 4,399,104 / 494,032,768 = **0.890%** (336 tensors) |
| True FLOP cost per LoRA step | **4.02 NT** (weight gradients are only **0.44%** of adaptation FLOPs) |
| 5 LoRA steps vs. 1 frozen answer | **10× FLOPs**, **13.5× wall clock** (550 ms vs. 41 ms) |
| Revert fidelity on real bf16 weights | **Bit-exact** — 0/8 scores differ, 0/6 repeated traces differ |

Two probe findings reshape the benchmark before any objective is written:

- **Degradation is a tokenizer-fragmentation effect.** `word_shuffle` fragments
  by 1.00× and costs only 0.060 on `ag_news`; `diacritic` fragments by 5.08×
  and costs 0.473. Any gain from a self-supervised LM objective here is about
  re-normalizing an unfamiliar surface encoding.
- **Scale buys most of the robustness.** `Qwen2.5-1.5B-Instruct` shrugs off
  most of the suite (`ag_news`: `case` −0.027, `homoglyph` −0.040, `transpose`
  −0.013); only `diacritic` (−0.353) and `leet` (−0.227) still bite.

See [Results](https://mamuncseru.github.io/Test-Time-Training-Agent/results/)
for every table.

## Quick start

```bash
git clone https://github.com/mamuncseru/Test-Time-Training-Agent.git
cd Test-Time-Training-Agent
pip install -r requirements.txt

pytest                                   # 67 passed, 1 skipped (CPU; needs cached ag_news/sst2 parquet)
python bench/probe.py --demos 0          # Phase 0b frozen probe (GPU)
python bench/verify_runtime.py           # Phase 1 LoRA attach / adapt / revert check (GPU)
```

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Isolation:** no adaptation objective may read `label` or `clean_text` | `UnlabeledItem` has neither field; `tests/test_isolation.py` checks types and objective sources |
| **Honest LoRA compute:** forward (`2NT`), activation gradients (`2NT`), and weight gradients (`2N_train T`) billed separately | `CallLedger` (`src/ttt/ledger.py`); hosts never self-report cost |
| **Bit-exact revert:** weights restored after every item, fresh optimizer per item, scoped RNG, TF32 off | `ModelHost.verify_revert()`, `tests/test_adapt_runtime.py`, and `bench/verify_runtime.py` |

## Status

| Phase | State |
| --- | --- |
| 0a: scaffold, `CallLedger`, 90-cell graded shift suite | ✅ Done |
| 0b: frozen probe across all 90 cells + demo/template sweeps | ✅ Done (moved operating point to 0-shot) |
| 1: `ModelHost` (`mock`/`hf`), LoRA attach/adapt/revert, harness | ✅ Done (bit-exact revert verified on A40) |
| 2: five self-supervised adaptation objectives + label oracle | ⏳ Not started |
| 3: stability sweeps, collapse detection, guardrails | ⏳ Not started |
| 4: compute-matched frozen baselines (prompt ensembling) | ⏳ Not started |
| 5–6: held-out `test` benchmark with paired CIs, final report | ⏳ Not started |

The full living plan, design decisions, and known limitations are in
[ROADMAP.md](ROADMAP.md).

## Layout

```
src/ttt/
  shift/            Item / UnlabeledItem, 11 corruptions, cached loaders, 90-cell suite
  backends/         ModelHost interface, CPU MockHost, HFHost (LoRA + revert), local snapshot resolver
  adapt/            AdaptConfig, AdaptBatch, AdaptTrace (Phase 2 objectives land here)
  ledger.py         CallLedger — single source of truth for FLOPs and wall clock
  tasks.py          Prompt templates, verbalizers, Scoring (SUM / MEAN / CALIBRATED)
  operating_point.py  Phase 0b selected cells (HEADROOM, CONTROLS, COLLAPSED) in code
  harness.py        Evaluation loop and JSONL score logging
  analysis.py       Accuracy, majority collapse rate, entropy, paired bootstrap CIs, recovery
bench/              probe.py, verify_runtime.py, Slurm wrappers (probe.sh, sweep.sh)
tests/              67 passing contract, suite, ledger, task, and runtime tests
docs/               this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
