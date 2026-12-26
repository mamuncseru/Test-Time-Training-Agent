# Concepts

This page explains the design behind the benchmark: why it uses a graded
synthetic shift suite instead of a stock dataset, how the three contracts are
enforced, and why LoRA's compute cost is ~4NT rather than 2NT.

---

## The central question

> Is a gradient step at test time worth more than the same FLOPs spent on
> inference — and does the answer depend on how far the input has drifted from
> the training distribution?

This project is the weight-space counterpart to test-time compute scaling
(spending budget on reasoning tokens). Here the test-time budget is spent on
**parameter updates**: after a test item arrives and before the model answers,
an objective builds training batches from the unlabeled context, takes a small
number of gradient steps, scores the item, and reverts the weights to their
exact starting state.

---

## The three contracts

A test-time-training result is only as trustworthy as its isolation, its compute
accounting, and its weight reversion. All three are enforced in code and tested
automatically.

### 1. The isolation contract

An adaptation objective may **never** see the gold label or the pre-corruption
clean text.

- `src/ttt/shift/base.py` defines two distinct frozen dataclasses: `Item`
  (used by the harness and scorer, carrying `label` and `clean_text`) and
  `UnlabeledItem` (passed to adaptation objectives, with **no `label` field and
  no `clean_text` field**).
- Trying to read `.label` on an `UnlabeledItem` raises `AttributeError`
  immediately rather than silently returning `None` or `0`.
- `tests/test_isolation.py` verifies both the type boundary and (once Phase 2
  lands) scans every module in `src/ttt/adapt/objectives/` to reject `.label`
  and `clean_text`, exempting only `oracle.py` (the ceiling arm, excluded from
  all headline numbers).

### 2. The compute contract (why LoRA costs ~4NT)

No host reports its own compute. Every forward pass, backward pass, and
optimizer step is charged to one shared `CallLedger` (`src/ttt/ledger.py`),
tagged by `<arm>.<phase>` (for example `frozen.answer`, `ttt.adapt`,
`ttt.answer`).

For a transformer with $N_{\text{total}}$ total parameters and
$N_{\text{trainable}}$ trainable parameters processing $T$ tokens:

$$
\begin{aligned}
\text{forward}   &= 2 \, N_{\text{total}} \, T \\
\text{backward}  &= \underbrace{2 \, N_{\text{total}} \, T}_{\text{activation gradients}}
                  + \underbrace{2 \, N_{\text{trainable}} \, T}_{\text{weight gradients}}
\end{aligned}
$$

Full fine-tuning has $N_{\text{trainable}} = N_{\text{total}}$, giving the
standard $6 N T$ per step. **LoRA shrinks only the weight-gradient term.**
Activation gradients must still flow back through every frozen layer to reach
the adapters. On `Qwen2.5-0.5B` with rank-8 LoRA (0.890% trainable), weight
gradients account for only **0.44%** of adaptation FLOPs, so a LoRA step costs
**4.02 NT** — not $2 N T$ and certainly not $2 (r/d) N T$.

LoRA buys optimizer **memory** and cheap reversion, not a free lunch in FLOPs.

!!! note "The `tokens_fwd` denominator"
    A training step charges the same $T$ tokens to both the forward entry and
    the backward entry, so `Totals.tokens` counts token-*passes* ($2T$ per
    step). Dividing FLOPs by `Totals.tokens` would misreport a 4NT step as 2NT.
    `CallLedger` tracks `Totals.tokens_fwd` (counting each token once on forward
    entries), and every per-token figure divides by `tokens_fwd`.

### 3. The revert contract

After every item, the model must return **bit-exact** to its pristine state.
`HFHost` (`src/ttt/backends/hf.py`) closes three silent failure modes:

| Failure mode | What goes wrong | Structural prevention |
| --- | --- | --- |
| **Optimizer state leak** | Adam moments survive to item $k$, turning the benchmark into a queue-order artefact | A fresh `AdamW` is constructed inside every `adapt()` call |
| **RNG leak** | Stochastic draws advance global PyTorch/CUDA RNGs, making later *frozen* scores depend on how many TTT items ran first | `adapt()` saves and restores CPU and CUDA RNG state in a `finally` block |
| **Numerics drift** | TF32 / autotuning makes restored weights numerically close but not bit-equal, hiding real leaks in noise | `allow_tf32 = False` for matmul and cuDNN; `verify_revert()` checks `torch.equal` tensor-by-tensor against the cloned pristine snapshot |

---

## Why a graded shift suite?

Stock shift benchmarks (MNLI matched/mismatched, WILDS, cross-domain sentiment)
give only one in-domain point and one shifted point:

1. **No severity axis.** One shifted set cannot answer *where* adaptation starts
   to pay versus where it wastes compute.
2. **Mixed mechanisms.** A self-supervised LM objective on the test input can
   re-normalize a surface distribution (orthography, casing, codepoints), but it
   cannot teach the model a new factual domain. Blending both into one score
   hides what adaptation actually did.
3. **Model scale.** At 0.5B parameters, hard NLI sets sit near chance.

The suite therefore applies **11 deterministic corruptions** across **4
severities** (plus clean severity 0) to two cached base datasets (`ag_news` and
`sst2`), yielding **90 cells** total.

### Separating tokenizer fragmentation from semantic damage

Five corruption families separate mechanisms by construction:

| Family | Corruptions | What changes |
| --- | --- | --- |
| Orthographic | `keyboard`, `transpose`, `leet`, `disemvowel` | Characters within words; subword fragmentation |
| Layout | `spacing`, `case` | Token boundaries and capitalization |
| Encoding | `homoglyph`, `diacritic` | Unicode codepoints; severe retokenization |
| Lexical | `word_shuffle`, `word_dropout` | Word order or deleted words |
| Framing | `template` | Wrapper markup around untouched text |

Two controls anchor the extremes:

- **`word_shuffle`** has the largest normalized edit distance in the suite
  (0.42 at s4) and **1.00×** token fragmentation — identical token multiset,
  permuted order.
- **`diacritic`** has **5.08×** token fragmentation at s4 while leaving every
  word readable.
- **`word_dropout`** deletes information (0.70× tokens at s4) and serves as the
  unrepairable control: apparent recovery there would indicate a leak.

---

## Deterministic label scoring and collapse detection

Classification is scored by **exact next-token label log-likelihood** with no
sampling, no temperature, and no decoding variance. Every verbalizer across all
templates encodes to a single distinct token under both Qwen2.5 tokenizers
(checked in `tests/test_hf_contract.py`), so scoring one item costs exactly one
forward pass and `Scoring.SUM` coincides with `Scoring.MEAN`.

Because `harness.py` logs the raw `logprob` vector for every item, analysis
(`src/ttt/analysis.py`) computes:

- **Accuracy** under `Scoring.SUM` or `Scoring.CALIBRATED` (subtracting the
  content-free `"N/A"` prior from `calibration_prompt()`).
- **Majority rate** (`majority_rate`): fraction of items assigned to the single
  most-predicted class. Cells with majority ≥ 0.70 are flagged as **collapsed**
  rather than degraded.
- **Label entropy** (`mean_entropy`): nats over the normalized label
  distribution, catching confident-and-wrong collapse.
- **Paired bootstrap CI** (`paired_delta`): bootstrap confidence interval over
  per-item `(adapted - frozen)` deltas, reporting `fixed` and `broken` counts
  separately so a +2 net gain that is +9/−7 is distinguished from +2/−0.
- **Recovery** (`recovery`): fraction of the corruption-induced gap
  $(\text{clean} - \text{shifted})$ closed by adaptation.
