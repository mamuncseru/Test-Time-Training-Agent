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
| Prompt | **0-shot** (instruction + query + cue) | Settled by Phase 0b, against expectation: 0-shot beat every k in {2,4,8,16} on 7 of 14 slice cells and is 3.9× cheaper. The k-shot prompt injects a label bias — on clean `ag_news` it predicted class 2 on 44/100 items against 25 true |
| Scoring rule | **`Scoring.SUM`** (raw log-prob; every verbalizer is one token, so `MEAN` coincides) | Contextual calibration helps only where there is prompt bias to repair. At 0-shot there is none, and it costs −0.033 on both clean and headroom cells, winning 4/16 |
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
  model naturally would.

Phase 0b removed the obvious way to spend that budget. Extra demonstrations buy
the frozen model **nothing** — 0-shot beats 2-, 4-, 8- and 16-shot on the slice,
and costs a quarter as much — so "hand the baseline more demos" is not a
baseline, it is a handicap. What remains for Phase 4 is prompt ensembling across
the three templates and majority vote over them, and that is a thinner set of
options than intended.

**This has to be disclosed rather than exploited.** A frozen model with little
to buy makes the compute comparison structurally favourable to test-time
training, and a reader is entitled to know that the denominator is weak because
the task offers the baseline no way to spend, not because adaptation is
extraordinary. The overhead ratio is therefore reported against the frozen
model's own *cheapest* configuration — 0-shot, 9.7e10 FLOPs/item — so nothing
is hidden behind an inflated baseline.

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
- [x] **Phase 0b — Probe.** Before building any adaptation: measure the frozen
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
      project.* **Done — and it moved the operating point; see below.**
- [x] **Phase 1 — Core runtime.** `ModelHost` (`mock` / `hf`), LoRA attach and
      exact revert with fingerprint verification, label-log-likelihood scoring,
      the eval harness, JSONL result logging. **Done — verified on the A40;
      see below.** Still to add: resume for interrupted runs.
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
- [ ] **Phase 4 — Baselines.** Frozen at matched FLOPs. Phase 0b killed the
      demonstration knob, so what is left is prompt ensembling over the three
      templates and majority vote. Plus the two cheap floors — majority class,
      and clean-text accuracy as the recovery ceiling — and the disclosure that
      the frozen arm has little to buy.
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

## Phase 0b findings — the probe moved the operating point

Frozen accuracy over all 90 cells, `val`, 150 items/cell, 13 500 records per
configuration, on one A40. The whole sweep is 56 s at 0-shot and 124 s at
4-shot, which is what makes it affordable to answer these questions *before*
building anything rather than after.

Clean accuracy, 0-shot:

| Model | `ag_news` (chance 0.25) | `sst2` (chance 0.50) |
| --- | --- | --- |
| `Qwen2.5-0.5B` | 0.807 | 0.887 |
| `Qwen2.5-1.5B-Instruct` | 0.840 | 0.947 |

### 1. There is headroom, and it is a specific 16 cells

Cells where the frozen model is still discriminating (≥ chance + 0.10, majority
class < 0.70) but has lost ≥ 0.15 from clean. These are where the benchmark
runs; everything else is a control.

| Cell | acc | gap from clean | majority | entropy | fragmentation |
| --- | --- | --- | --- | --- | --- |
| `ag_news/leet/s4` | 0.493 | 0.313 | 0.51 | 0.88 | 3.24× |
| `ag_news/disemvowel/s4` | 0.573 | 0.233 | 0.36 | 0.86 | 1.52× |
| `ag_news/case/s3` | 0.587 | 0.220 | 0.41 | 0.77 | 2.17× |
| `ag_news/keyboard/s4` | 0.593 | 0.213 | 0.34 | 0.71 | 1.77× |
| `ag_news/case/s4` | 0.607 | 0.200 | 0.36 | 0.75 | 2.20× |
| `ag_news/leet/s3` | 0.620 | 0.187 | 0.37 | 0.66 | 2.57× |
| `ag_news/homoglyph/s4` | 0.647 | 0.160 | 0.39 | 0.71 | 2.71× |
| `sst2/leet/s4` | 0.607 | 0.280 | 0.65 | 0.60 | 3.24× |
| `sst2/diacritic/s3` | 0.620 | 0.267 | 0.68 | 0.63 | 3.81× |
| `sst2/keyboard/s4` | 0.620 | 0.267 | 0.69 | 0.52 | 1.77× |
| `sst2/case/s3` | 0.640 | 0.247 | 0.51 | 0.51 | 2.17× |
| `sst2/case/s4` | 0.667 | 0.220 | 0.51 | 0.46 | 2.20× |
| `sst2/leet/s3` | 0.667 | 0.220 | 0.57 | 0.53 | 2.57× |
| `sst2/homoglyph/s4` | 0.693 | 0.193 | 0.55 | 0.44 | 2.71× |
| `sst2/disemvowel/s3` | 0.713 | 0.173 | 0.56 | 0.46 | 1.43× |
| `sst2/diacritic/s2` | 0.733 | 0.153 | 0.54 | 0.51 | 2.74× |

**Four cells were rejected for having collapsed rather than degraded** —
`ag_news/diacritic/s3` and `s4` (majority 0.71 and 0.88), `sst2/diacritic/s4`
(0.84), `sst2/disemvowel/s4` (0.70). `ag_news/diacritic/s4` scores 0.333 against
a chance of 0.25 while assigning 88% of items to one class: it is not a hard
cell, it is a model that has stopped discriminating, and "recovering accuracy"
there would mean something different from what it means everywhere else. They
are kept in the suite and reported separately, because that collapse signature
is exactly what Phase 3 has to watch for when entropy minimization is the
objective.

### 2. Degradation tracks tokenizer fragmentation, not edit distance

Spearman correlation across the eleven corruptions, between accuracy lost at
severity 4 and each candidate measure of "how far the input moved":

| Model / base | vs. **fragmentation** | vs. edit distance |
| --- | --- | --- |
| 0.5B / `ag_news` | **+0.76** | +0.59 |
| 0.5B / `sst2` | **+0.83** | +0.45 |
| 1.5B / `ag_news` | +0.64 | +0.55 |
| 1.5B / `sst2` | +0.66 | +0.59 |

The controls behave as designed and carry the argument. `word_shuffle` is the
largest character-level shift in the suite and fragments by exactly 1.00×; it
costs the 0.5B model **0.060** on `ag_news`. `spacing` costs **0.027**.
`template` costs **0.013**, and on `sst2` is slightly *positive*. Meanwhile
`leet` (3.24×) costs 0.313 and `diacritic` (5.08×) costs 0.473.

So this model is almost indifferent to word order, whitespace and markup, and is
damaged specifically by having its input re-tokenized into unfamiliar pieces.
That is the single most useful thing the probe returned, because it makes the
Phase 2 hypothesis a real hypothesis: a self-supervised LM objective on the test
input can plausibly re-normalize a surface encoding, and the suite now has both
a place where that should pay and controls where it should do nothing.

### 3. Demonstrations buy nothing — which removes a planned baseline

Mean accuracy over a 14-cell slice, `Qwen2.5-0.5B`:

| demos | mean acc | prompt tokens | FLOPs/item | cells won |
| --- | --- | --- | --- | --- |
| **0** | **0.720** | 98 | **9.7e10** | **7 / 14** |
| 2 | 0.674 | 221 | 2.2e11 | 1 / 14 |
| 4 | 0.704 | 311 | 3.1e11 | 4 / 14 |
| 8 | 0.684 | 477 | 4.7e11 | 1 / 14 |
| 16 | 0.704 | 850 | 8.4e11 | 1 / 14 |

Zero-shot is the best configuration *and* the cheapest, by 3.9×. On clean
`ag_news` the gap is 0.850 against 0.760 — the k-shot prompt is actively
harmful, and the mechanism is visible in the predictions: 4-shot assigns 44 of
100 items to class 2 against 25 true, with class 3 recall falling from 0.72 to
0.44. It is ordinary in-context label bias, and contextual calibration repairs
part of it (+0.023 on clean at 4-shot) — which is precisely why calibration is
*not* worth its cost at 0-shot, where there is no bias to repair.

Two consequences, one of them a design change:

- The operating point moves to **0-shot**, and every clean and headroom number
  above is measured there.
- **The compute-matched baseline loses its main lever.** "Give the frozen model
  the TTT arm's FLOPs and let it buy demonstrations" was the plan; it would now
  make the baseline *worse*. Phase 4 is left with prompt ensembling over the
  three templates, and the honest disclosure that the frozen arm has little to
  spend its budget on.

Only the leave-one-out objective needs demonstrations in the prompt at all. It
keeps its own k-shot configuration, with its own frozen control at matched
demos, so that arm is compared like-for-like rather than against the 0-shot
number.

### 4. Robustness is mostly bought by scale, which bounds the claim

`Qwen2.5-1.5B-Instruct` barely degrades on `ag_news`: `case` −0.027, `homoglyph`
−0.040, `spacing` +0.020, `transpose` −0.013, `word_shuffle` −0.020. Only
`diacritic` (−0.353) and `leet` (−0.227) still bite. Three times the parameters
removes most of what the 0.5B model loses to surface shift.

That is worth stating plainly because it bounds what this project can claim.
Test-time training is being measured where it has the most room — a small model
under a shift a larger model shrugs off. The 1.5B arm stays in the benchmark as
the scale check, and if the gain vanishes there, that is a finding about where
adaptation is worth its cost rather than a failure of the method.

## Phase 1 verification — the revert contract holds on real weights

`tests/test_adapt_runtime.py` checks that the *interface* makes leaks
inexpressible; those run on CPU against the mock. `bench/verify_runtime.py`
checks that the implementation honours the contract on an A40, with real LoRA,
real gradients and real bf16 arithmetic. Every check passes:

| Check | Result |
| --- | --- |
| LoRA r=8 trainable fraction | 4 399 104 / 494 032 768 = **0.890%** (336 tensors) |
| A freshly attached adapter changes no score | pass — B is zero-init, so it is the identity |
| The objective decreases | 4.1974 → 3.6258 over 5 steps (−0.5715) |
| Adaptation changes scores | pass |
| Revert is **bit-identical** to baseline | pass — 0/8 scores differ |
| Reverted adapter ≡ disabled adapter | pass |
| Optimizer state does not survive an item | pass — 0/6 repeated traces differ |
| Frozen scores independent of queue position | pass |

The last two are the leaks that would have been invisible in the numbers. A
warm Adam state would make item *k* adapt differently from item 1 on identical
input, and the benchmark would be measuring position in the queue; a leaked RNG
would make the *frozen* arm's scores depend on how many TTT items preceded it,
which is worse, because the baseline is supposed to be the fixed point. Both are
prevented structurally — a fresh optimizer per item, and adaptation wrapped in a
saved/restored generator state — and both are now measured rather than argued.

### What a gradient step actually costs

| Quantity | Measured |
| --- | --- |
| FLOPs per LoRA step | **4.02 NT** (predicted 4NT) |
| Weight-gradient share of adaptation FLOPs | **0.44%** |
| 5 steps vs. one frozen answer, FLOPs | **10×** |
| 5 steps vs. one frozen answer, wall clock | **13.5×** (550 ms vs 41 ms) |

The 0.44% is the compute contract paying for itself. LoRA removes almost the
entire weight-gradient term — and it is *worth almost nothing*, because that
term was 0.44% of the bill. Everything else is the forward pass and the
activation gradients that still have to cross all 494M frozen parameters. A
ledger that had charged LoRA `2·r/d·NT` would have reported this adaptation as
roughly half its true cost, and the headline of this project is a cost
comparison.

Wall clock (13.5×) exceeds FLOPs (10×) because a five-step adaptation on one
short document is small-batch work with optimizer overhead per step, while the
frozen forward pass batches across items. That gap is real and gets reported:
FLOPs are the fair algorithmic comparison, seconds are what a deployment pays.

**The FLOP-per-token denominator was wrong until this run caught it.** `Totals.
tokens` counts token-*passes* — a training step charges the same tokens to both
the forward and the backward — so dividing FLOPs by it reported a 4NT step as
2.01NT. The ledger now also tracks `tokens_fwd`, which counts each token once,
and every per-token figure divides by that. The arithmetic was correct
throughout; the check written to confirm it was not, which is a useful reminder
that an accounting contract needs its own test rather than a plausible-looking
assertion.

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

*(Written from results, not hopes. Updated as phases land.)*

- **The primary shift is synthetic.** The graded suite is what makes
  "where does adaptation start to pay" answerable at all, but it is
  corruption, not a natural domain change. The natural-shift arm promised in
  "Why not a stock benchmark" is still owed, and until it lands the claim is
  about surface corruption specifically.
- **The effect, if any, will be about re-encoding rather than about
  understanding.** Phase 0b showed the 0.5B model is nearly indifferent to word
  order (`word_shuffle`, −0.060), whitespace (`spacing`, −0.027) and markup
  (`template`, −0.013), and is damaged almost entirely by tokenizer
  fragmentation (ρ = +0.76 / +0.83). So any gain this benchmark can detect is a
  gain in re-normalizing an unfamiliar surface form. That is a real and useful
  thing for adaptation to do; it is not "the model learned the domain".
- **Robustness is mostly bought by scale, so the claim is bounded to small
  models.** `Qwen2.5-1.5B-Instruct` shrugs off most of the suite (`ag_news`:
  `case` −0.027, `homoglyph` −0.040, `transpose` −0.013). Test-time training is
  being measured where it has the most room.
- **The compute comparison is structurally favourable to TTT**, because the
  frozen model has almost nothing to buy with extra inference FLOPs — extra
  demonstrations make it *worse* (Phase 0b §3). The overhead ratio is reported
  against the frozen model's cheapest configuration so this is visible rather
  than hidden, but it remains a weakness of the comparison, not a strength of
  the method.
- **150 items per cell is ±0.04 at one standard error.** Cell-level accuracies
  are coarse. The paired per-item design is what makes the *deltas* precise
  enough to report; individual cell accuracies should not be read to three
  digits.
- **Two bases, both English, both short-text classification.** Nothing here
  speaks to generation, long context, or languages whose tokenization behaves
  differently under the same corruptions.

## Layout

```
src/ttt/
  shift/         base.py (Item / UnlabeledItem), corruptions.py (the registry),
                 datasets.py (cached loaders), suite.py (cells, splits, pool)
  backends/      base.py (ModelHost), mock.py (deterministic, CPU), hf.py,
                 paths.py (local snapshot resolver — Slurm jobs have no network)
  adapt/         config.py (AdaptConfig / AdaptBatch / AdaptTrace),
                 objectives/ (the five + oracle),
                 guardrails.py (trust region, early stop, accept/reject)
  ledger.py      CallLedger — the single source of truth for compute spent
  tasks.py       Prompt construction, verbalizers, and the scoring rule
  operating_point.py  The cells Phase 0b selected, in code rather than prose
  harness.py     The eval loop: interleaved frozen / TTT, JSONL logging, resume
  analysis.py    Paired bootstrap, flip rates, gain-vs-cost curves
  report.py      Markdown + HTML + JSON
  cli.py         probe | eval | sweep | report

bench/
  probe.py       Phase 0b: frozen accuracy over every cell
  probe.sh       sbatch wrapper — `--gres=gpu:a40:1`, HF_HUB_OFFLINE
  sweep.sh       demonstration-count and template sweeps
```
