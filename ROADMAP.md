# Roadmap — Test-Time Training Agent

Living plan. Updated as phases land.

**Goal.** Take a small open-weights model, and at inference time — *after* the
test input has arrived and *before* the answer is produced — build a
self-supervised objective out of the input itself, take a handful of gradient
steps on it, answer, and then put the weights back exactly as they were.
Benchmark that against the same model frozen, on inputs drawn from a shifted
distribution, and report the accuracy gain **against what the gradient steps
cost**.

The question is not "does adapting to the test input help." With enough steps,
a large enough learning rate, and a label to peek at, of course it does. The
real question is:

> **Is a gradient step at test time worth more than the same FLOPs spent on
> inference — and does the answer depend on how far the input has drifted from
> the training distribution?**

Both halves have to be answered with numbers, or the result is a demo rather
than a benchmark. This is the weight-space counterpart to the sibling
`test_time_compute_reasoning_engine`, and the two are natural controls for each
other: that project spends the test-time budget on *tokens*, this one spends it
on *parameters*, and the matched-compute baseline here is literally that
project's thesis.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| Compute | Slurm `gpu` partition, `nedc_[006-008,011]` idle — 4× A40 48GB | Same cluster as the sibling projects. One A40 holds a 0.5B model, its gradients, and an Adam state with room to spare |
| Model | `Qwen2.5-0.5B` primary, `Qwen2.5-1.5B-Instruct` as a scale check — both already in the local HF cache | Small enough that a few gradient steps are cheap *relative to* a forward pass, which is the entire premise. At 7B the adaptation would dominate and the compute question answers itself trivially |
| Adaptation surface | **LoRA** (r=8, attn + MLP projections) as the headline, **full-model** and **LayerNorm-only** as arms | Revert is exact and free with LoRA — drop the adapter. Full-model revert needs a verified snapshot, which is a stability issue in its own right and gets measured rather than assumed |
| Task format | Closed-set classification scored by **label log-likelihood**, no sampling | Deterministic and seed-free at eval time. A generative metric would mix decoding noise into an effect we expect to be small |
| Shift | A **graded** shift suite (severity 0–4) over cached base datasets, not a single shifted test set | A one-point shift can only answer "did it help". A severity axis answers "where does it start to pay", which is the actual finding. See "Why not a stock benchmark" |
| Accounting | Every forward, backward and optimizer step charged to one shared `CallLedger`, in analytic FLOPs *and* wall clock | Same contract as the sibling projects. A method that self-reports its own cost flatters itself — and LoRA in particular invites a wrong FLOP count (see the compute contract) |
| Oracle arm | TTT on the **true label** of the test item | The ceiling. Excluded from every headline number; it exists so a null result can be read as "the objective is wrong" rather than "adaptation cannot help here" |
| Determinism | Fixed seeds; corruption is a pure function of `(uid, shift, severity)`; revert verified by state-dict hash | "The weights came back" must be a measurement, not a hope |

## The three contracts

A test-time-training result is only as honest as its isolation, its accounting,
and its revert. All three are enforced in code, not by convention.

### 1. The isolation contract — the objective may never see the label

The adaptation objective is built by an `Objective`, which is handed the test
item's **`text` only** — the `Item` it receives has its `label` field stripped,
and `tests/test_isolation.py` asserts that structurally. Everything the
adapted model knows about the answer it has to infer from the input, the
in-context demonstrations, and its own pretraining.

This is the single easiest thing to get wrong, and the failure is silent: an
objective that trains on the gold label is not test-time training, it is
fine-tuning on the test set, and every number derived from it is worthless.
The one deliberate exception is `objectives/oracle.py`, which *does* read the
label — it exists precisely to measure the ceiling, is excluded from all
headline numbers, and is the single module the isolation test exempts.

### 2. The compute contract — compare at matched FLOPs, and count LoRA honestly

A forward pass over `T` tokens of an `N`-parameter model costs about `2NT`
FLOPs. A training step costs about `6NT` — forward, activation gradients,
weight gradients. **LoRA does not change this by much.** It removes the weight-
gradient term for the frozen base, but activation gradients still flow through
every frozen layer, so a LoRA step costs roughly `4NT`, not `2·r/d · NT`. LoRA
buys optimizer *memory*, not compute.

Getting this wrong would make TTT look roughly twice as cheap as it is, so the
ledger models the three terms separately:

```
forward   : 2 · N_total     · T
backward  : 2 · N_total     · T   (activation gradients — paid even under LoRA)
          + 2 · N_trainable · T   (weight gradients)
```

and every comparison is reported twice:

- **Per-item accuracy**, the natural unit.
- **Per-FLOP and per-second**, against a **compute-matched frozen baseline**
  handed the TTT arm's measured budget and allowed to spend it the way a frozen
  model naturally would — more in-context demonstrations, more label-scoring
  passes under prompt ensembling, self-consistency over prompt variants.

If TTT cannot beat the frozen model at equal spend, that is the result, and it
gets reported as the result.

### 3. The revert contract — the model must come back bit-exact

After each item the adapted weights are discarded and the base model restored.
`ModelHost.fingerprint()` hashes the trainable state and the check runs after
*every* item, not once in a smoke test. Three ways this silently fails, all of
which get their own regression test:

- **Optimizer state leaks.** Adam moments survive into the next item, so item
  *k* is adapted from a warm optimizer and the benchmark measures an ordering
  artefact. The optimizer is rebuilt per item.
- **RNG leaks.** Dropout draws advance a global generator, so the frozen
  baseline's scores depend on how many TTT items ran before it. Adaptation runs
  under a scoped generator.
- **Non-determinism masquerading as reversion.** TF32 and cuDNN autotuning make
  "restored" weights numerically equal but not bit-equal, which hides a real
  leak in the noise. The fingerprint is over exact bytes and the numerics flags
  are pinned.

## Why not a stock benchmark

MNLI matched/mismatched, WILDS, and the standard cross-domain sentiment sets
were all considered and rejected as the *primary* axis:

- **A single shift level cannot locate the effect.** Every one of them gives one
  in-domain set and one shifted set. That answers "did TTT help on this pair"
  and nothing else. The interesting claim — that adaptation pays in proportion
  to how far off-manifold the input is, and is a waste in-domain — needs a
  severity knob, and none of them have one.
- **The shift has to be one the objective could plausibly repair.** A
  self-supervised LM objective on the test input can re-normalize a *surface*
  distribution — unfamiliar orthography, spacing, register. It cannot teach the
  model a new fact. Mixing both kinds of shift into one number produces an
  average that means nothing. The suite separates them by construction.
- **A 0.5B model is at chance on the hard stock sets.** On MNLI it would be
  measuring noise, and a gain from noise to noise is not a gain.

So the primary axis is a **graded corruption suite** in the spirit of ImageNet-C
— synthetic, deterministic, severity-parameterized, applied to cached base
datasets whose clean accuracy is known. Synthetic is a real limitation, and it
is why the *secondary* axis is a natural shift (cross-domain sentiment, and a
genre split), reported alongside as an external-validity check. If the effect
exists only under synthetic corruption, that gets said plainly.

## The shift suite

Base datasets, both already in the local HF cache so the suite builds offline:

| Base | Task | Classes | Eval pool |
| --- | --- | --- | --- |
| `ag_news` | news topic | 4 (World / Sports / Business / Sci-Tech) | 7 600 test |
| `glue/sst2` | sentiment | 2 (negative / positive) | 872 validation |

Each corruption is a pure function of `(uid, name, severity)`, so the suite is
reproducible without shipping data. Severity 0 is the clean text, and is the
in-domain control that TTT must *not* damage.

| Family | Corruption | What it perturbs | Repairable by an LM objective? |
| --- | --- | --- | --- |
| Orthographic | `keyboard`, `transpose`, `leet`, `disemvowel` | Character identity; tokenization fragments | Plausibly — the surface is novel, the content is not |
| Layout | `spacing`, `case` | Token boundaries and casing | Plausibly |
| Encoding | `homoglyph`, `diacritic` | Codepoints; near-total retokenization | The hardest case — the model may have no representation to re-normalize toward |
| Lexical | `word_shuffle`, `word_dropout` | Word order and content | Partly — order is recoverable, dropped content is not |
| Framing | `template` | Markup and layout *around* the text; characters untouched | Different mechanism entirely; the negative control for "it's just tokenization" |

Two families are load-bearing as controls, and Phase 0a measurement (below)
turned that from an intention into a property of the suite:

- **`word_shuffle` fragments the input by exactly 1.00×** — it permutes words,
  so the multiset of tokens is unchanged and only the order shifts. It is the
  pure *semantic* shift.
- **`diacritic` fragments by 5.08×** while leaving every word readable. It is
  the pure *tokenizer* shock.

So if test-time training helps on `diacritic` and not on `word_shuffle`, the
finding is specifically that a self-supervised LM objective re-normalizes a
surface encoding — which is sharper, and more useful, than "adaptation works".
`template` sits alongside as the framing control, changing the wrapper without
touching a single character inside a word.

## Phases

- [x] **Phase 0a — Scaffold, ledger, and the shift suite.** Repo, this roadmap,
      the corruption registry, the base-dataset loaders, the split policy, the
      `CallLedger`, prompt construction, and the local-snapshot resolver that
      lets everything load inside a network-less Slurm job. **Done — validated
      below.**
- [ ] **Phase 0b — Probe.** Before building any adaptation: measure the frozen
      model's accuracy across every (base × family × severity) cell on the A40.
      Three questions, in order.
      **(i)** Is there headroom — a cell where the frozen model is well above
      chance and well below its clean score? If no such cell exists the
      benchmark is unbuildable, and that is the finding.
      **(ii)** Does accuracy degrade with *fragmentation* or with *semantic
      damage*? Phase 0a showed those two axes are nearly orthogonal across the
      suite, so the frozen degradation curve can separate them — and that
      determines which objectives in Phase 2 are even plausible.
      **(iii)** Which scoring rule (`sum` / `mean` / `calibrated`) and how many
      demos, fixed once on `dev` and then frozen for every arm.
      *This phase is allowed to change the design, as it did in the sibling
      project.*
- [ ] **Phase 1 — Core runtime.** `ModelHost` (`mock` / `hf`), LoRA attach and
      exact revert with fingerprint verification, label-log-likelihood scoring,
      the eval harness, JSONL result logging, resume.
- [ ] **Phase 2 — Adaptation objectives.** The research core. Five objectives
      built from the context alone, measured separately before any are combined:
      causal-LM on the test input, span-infilling reconstruction, leave-one-out
      over the in-context demonstrations, prediction-entropy minimization, and
      retrieval over an unlabeled shifted pool. Plus the label oracle as ceiling.
- [ ] **Phase 3 — Stability.** Learning rate × steps sweeps to find the
      divergence boundary, gradient-norm and entropy traces, collapse detection,
      the guardrails that stop a bad adaptation (trust region, early stop,
      accept-only-if-loss-improved), and the revert regression tests. Expected
      to be the phase with the most findings, and the one the brief explicitly
      asks to document.
- [ ] **Phase 4 — Baselines.** Frozen at matched FLOPs: more demonstrations,
      prompt ensembling, self-consistency. Plus the two cheap floors — majority
      class, and clean-text accuracy as the recovery ceiling.
- [ ] **Phase 5 — Benchmark.** Held-out test cells, all arms, all severities.
      Accuracy, paired bootstrap CIs on the *paired* per-item deltas, FLOPs and
      seconds per item, and the accuracy-gain-vs-cost curve that the brief asks
      for.
- [ ] **Phase 6 — Report.** Markdown + self-contained HTML + JSON, with the
      adaptation objective and the stability issues documented from the traces,
      and findings derived from the numbers.

## Phase 0a validation

The suite builds offline from the local HF cache, and every property the later
phases lean on is a test rather than a claim. 46 tests, 1 skipped (the
objectives isolation check, which lands with Phase 2).

**Splits.** Carved from a fixed permutation, `pool` first so a later resize of
`dev` cannot move items into or out of the unlabeled pool:

| Base | pool | dev | val | test | available |
| --- | --- | --- | --- | --- | --- |
| `ag_news` | 1 500 | 600 | 1 500 | 2 500 | 7 600 |
| `sst2` | 150 | 100 | 250 | 372 | 872 |

All four ranges are disjoint in both bases, `pool ∩ (dev ∪ val ∪ test) = ∅`, and
a cell holds its item identities fixed across every severity — so a severity
curve is 40 fixed documents getting progressively harder, not 40 fresh draws per
point. **90 cells** total (2 bases × [1 clean control + 11 shifts × 4
severities]).

**The severity axis is ordered.** Mean character edit distance, normalized by
document length, over 40 `ag_news` val items:

| Corruption | family | s1 | s2 | s3 | s4 |
| --- | --- | --- | --- | --- | --- |
| `word_shuffle` | lexical | 0.12 | 0.25 | 0.36 | 0.42 |
| `case` | layout | 0.08 | 0.21 | 0.35 | 0.56 |
| `diacritic` | encoding | 0.08 | 0.19 | 0.35 | 0.56 |
| `word_dropout` | lexical | 0.06 | 0.12 | 0.24 | 0.31 |
| `leet` | orthographic | 0.04 | 0.11 | 0.20 | 0.32 |
| `disemvowel` | orthographic | 0.04 | 0.09 | 0.15 | 0.23 |
| `homoglyph` | encoding | 0.03 | 0.08 | 0.17 | 0.26 |
| `keyboard` | orthographic | 0.03 | 0.07 | 0.13 | 0.20 |
| `transpose` | orthographic | 0.03 | 0.06 | 0.10 | 0.16 |
| `template` | framing | 0.00 | 0.01 | 0.15 | 0.21 |
| `spacing` | layout | 0.01 | 0.02 | 0.03 | 0.05 |

Monotone for all eleven. It was not, at first: `template`'s four frames were
ordered by how exotic they felt rather than by how much markup they inject,
which produced injected-character counts of 12 / 6 / 76 / 50 — severity 2 was a
*milder* shift than severity 1. Every "gain rises with severity" plot built on
that axis would have carried a dent that looked like a finding. The
monotonicity test caught it before any model had been run.

**Edit distance is the wrong severity metric, and that is the useful part.**
Tokens per item relative to clean, under the `Qwen2.5-0.5B` tokenizer (clean
mean: 47.3 tokens/item):

| Corruption | s1 | s2 | s3 | s4 | what it is |
| --- | --- | --- | --- | --- | --- |
| `diacritic` | 1.77 | 2.74 | 3.81 | **5.08** | near-total retokenization, words still readable |
| `leet` | 1.41 | 1.98 | 2.57 | 3.24 | |
| `homoglyph` | 1.27 | 1.66 | 2.19 | 2.71 | visually identical, lexically alien |
| `case` | 1.43 | 1.88 | 2.17 | 2.20 | |
| `keyboard` | 1.17 | 1.35 | 1.57 | 1.77 | |
| `disemvowel` | 1.14 | 1.32 | 1.43 | 1.52 | |
| `transpose` | 1.07 | 1.16 | 1.30 | 1.44 | |
| `template` | 1.00 | 1.02 | 1.16 | 1.42 | |
| `spacing` | 1.02 | 1.07 | 1.09 | 1.15 | |
| `word_shuffle` | 1.00 | 1.00 | 1.00 | **1.00** | identical token multiset, permuted |
| `word_dropout` | 0.94 | 0.88 | 0.76 | 0.70 | information removed, not re-encoded |

The two orderings barely agree. `word_shuffle` is the *largest* edit-distance
shift in the suite and causes **zero** fragmentation; `spacing` is the smallest
edit-distance shift and Qwen's BPE absorbs it almost completely (1.15×);
`diacritic` and `case` are tied on edit distance and differ 2.3× on tokens.

That near-orthogonality is what makes the suite worth having. It gives every
corruption a coordinate in (tokenizer shock × semantic damage), with clean
extremes at both ends, so Phase 0b can ask *which axis the frozen model's
accuracy actually falls along* — and Phase 2 can then ask whether test-time
training repairs the same axis or a different one. A single shifted test set
answers neither question.

`word_dropout` is deliberately non-monotone here: it deletes tokens rather than
re-encoding them, so fragmentation falls while damage rises. It is the one
corruption that destroys information, and it is in the suite as the case no
objective should be able to repair — apparent recovery there is evidence of a
leak, not of a strong method.

## What gets measured

Accuracy gain is the headline, but on its own it cannot distinguish a method
that works from one that was handed a bigger budget, or a real adaptation from a
lucky reshuffle of a near-tie. The full set:

| Metric | Why it is here |
| --- | --- |
| **Accuracy, per (base × family × severity)** | The headline. Never averaged across severities into one number — that average is exactly what hides the finding |
| **Paired per-item delta** | TTT and frozen see identical items. The paired delta has far lower variance than the difference of accuracies, and its bootstrap CI is the honest significance statement |
| **Flip rate, both directions** | How many items TTT fixed *and* how many it broke. A +2 point net gain that is +9/−7 is a different method than one that is +2/−0 |
| **FLOPs and seconds per item** | What the gain costs. Split into forward / activation-gradient / weight-gradient so the LoRA accounting is auditable |
| **Adaptation loss trace** | Did the objective actually go down? An objective that does not decrease cannot be credited with a gain that appears anyway |
| **Prediction entropy, before and after** | The fingerprint of entropy-collapse: confident and wrong is the characteristic TTT failure |
| **Gradient norm per step** | The early warning for divergence, and the trigger for the trust-region guardrail |
| **Revert fidelity** | Fraction of items where the post-revert fingerprint matched. Anything below 1.000 invalidates the run |
| **Clean-text accuracy** | The recovery ceiling. "TTT recovered 40% of the gap the corruption opened" is interpretable; "+3.1 points" is not |
| **Oracle-label gain** | The ceiling on what *any* objective could reach. Separates "our objective is weak" from "this shift is not adaptable" |

## Evaluation protocol

Eval cells are drawn from fixed index ranges of the cached base datasets, split
three ways with no overlap, and with an unlabeled adaptation pool disjoint from
all three so the retrieval objective cannot retrieve an eval item.

- **dev** — builds prompts, verbalizers, and the mock calibration.
- **val** — chooses every hyperparameter: learning rate, step count, LoRA rank,
  which objective, and the guardrail thresholds.
- **test** — held out. Read **once**, by the report.

Both arms see the identical item sequence in the identical order, and the frozen
arm is re-scored *interleaved* with the TTT arm rather than in a separate pass,
so any drift in the host is charged to both equally.

## Known limitations

*(To be written from results, not hopes. Empty until Phase 0b returns
numbers.)*

## Layout

```
src/ttt/
  shift/         base.py (Item / UnlabeledItem), corruptions.py (the registry),
                 datasets.py (cached loaders), suite.py (cells, splits, pool)
  backends/      base.py (ModelHost), mock.py (deterministic, CPU), hf.py,
                 paths.py (local snapshot resolver — Slurm jobs have no network)
  adapt/         objectives/ (the five + oracle), engine.py (the step loop),
                 guardrails.py (trust region, early stop, accept/reject)
  ledger.py      CallLedger — the single source of truth for compute spent
  tasks.py       Prompt construction and label verbalizers
  harness.py     The eval loop: interleaved frozen / TTT, JSONL logging, resume
  analysis.py    Paired bootstrap, flip rates, gain-vs-cost curves
  report.py      Markdown + HTML + JSON
  cli.py         probe | eval | sweep | report
```
