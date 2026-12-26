# Results

All numbers below come from Phase 0a suite validation, Phase 0b frozen probes
(`val` split, 150 items/cell, 90 cells = 13,500 records per model on an NVIDIA
A40), and Phase 1 runtime verification (`bench/verify_runtime.py`).

<div class="ag-verdict" markdown>

**Status.** Phases 0a, 0b, and 1 are complete and measured. **No test-time
training objective has been benchmarked yet** (Phases 2–5). What the probe has
already settled is *where* adaptation has room to work, *why* the frozen model
breaks (tokenizer fragmentation, not word order or markup), *what* the operating
point is (0-shot), and *what* a LoRA step honestly costs (**4.02 NT**, 13.5×
wall clock for 5 steps).

</div>

---

## Phase 0a: Edit distance vs. tokenizer fragmentation

Mean character edit distance (normalized by document length) and token count
relative to clean under the `Qwen2.5-0.5B` tokenizer (clean mean: 47.3
tokens/item) over 40 `ag_news` validation items:

| Corruption | Family | Edit s1→s4 | s1 | s2 | s3 | s4 |
| --- | --- | --- | --- | --- | --- | --- |
| `diacritic` | encoding | 0.08 → 0.56 | 1.77× | 2.74× | 3.81× | **5.08×** |
| `leet` | orthographic | 0.04 → 0.32 | 1.41× | 1.98× | 2.57× | **3.24×** |
| `homoglyph` | encoding | 0.03 → 0.26 | 1.27× | 1.66× | 2.19× | **2.71×** |
| `case` | layout | 0.08 → 0.56 | 1.43× | 1.88× | 2.17× | 2.20× |
| `keyboard` | orthographic | 0.03 → 0.20 | 1.17× | 1.35× | 1.57× | 1.77× |
| `disemvowel` | orthographic | 0.04 → 0.23 | 1.14× | 1.32× | 1.43× | 1.52× |
| `transpose` | orthographic | 0.03 → 0.16 | 1.07× | 1.16× | 1.30× | 1.44× |
| `template` | framing | 0.00 → 0.21 | 1.00× | 1.02× | 1.16× | 1.42× |
| `spacing` | layout | 0.01 → 0.05 | 1.02× | 1.07× | 1.09× | 1.15× |
| `word_shuffle` | lexical | 0.12 → 0.42 | 1.00× | 1.00× | 1.00× | **1.00×** |
| `word_dropout` | lexical | 0.06 → 0.31 | 0.94× | 0.88× | 0.76× | 0.70× |

The two axes are nearly orthogonal: `word_shuffle` has a large edit distance
(0.42) with zero fragmentation (1.00×), while `diacritic` and `case` tie on edit
distance (0.56) yet differ by 2.3× on token fragmentation.

---

## Phase 0b: Frozen probe (90 cells, 0-shot)

Clean 0-shot accuracy (`val`, 150 items/cell):

| Model | `ag_news` (chance 0.25) | `sst2` (chance 0.50) |
| --- | --- | --- |
| `Qwen2.5-0.5B` | 0.807 | 0.887 |
| `Qwen2.5-1.5B-Instruct` | 0.840 | 0.947 |

### Degradation tracks tokenizer fragmentation

Spearman correlation across the eleven corruptions between accuracy lost at
severity 4 and each shift metric:

| Model / base | vs. **fragmentation** | vs. edit distance |
| --- | --- | --- |
| `Qwen2.5-0.5B` / `ag_news` | **+0.76** | +0.59 |
| `Qwen2.5-0.5B` / `sst2` | **+0.83** | +0.45 |
| `Qwen2.5-1.5B-Instruct` / `ag_news` | +0.64 | +0.55 |
| `Qwen2.5-1.5B-Instruct` / `sst2` | +0.66 | +0.59 |

On `ag_news` at severity 4 (`Qwen2.5-0.5B`), `word_shuffle` (1.00×) costs only
**0.060**, `spacing` (1.15×) costs **0.027**, and `template` (1.42×) costs
**0.013**. Meanwhile `leet` (3.24×) costs **0.313** and `diacritic` (5.08×)
costs **0.473**.

### The 16 headroom cells

Cells where `Qwen2.5-0.5B` is still discriminating (≥ chance + 0.10, majority
class < 0.70) while having lost ≥ 0.15 from clean. Locked in
`src/ttt/operating_point.py` as `HEADROOM`:

| Cell | Acc | Gap | Maj | H | Frag |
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

Four cells were separated into `COLLAPSED` because the frozen model already
collapsed onto a single class (majority ≥ 0.70): `ag_news/diacritic/s3` (0.433,
maj 0.71), `ag_news/diacritic/s4` (0.333, maj 0.88), `sst2/diacritic/s4` (0.527,
maj 0.84), and `sst2/disemvowel/s4` (0.667, maj 0.70).

### Demonstration sweep: why 0-shot won

Mean accuracy over the 14-cell sweep slice (`Qwen2.5-0.5B`, `n=100`):

| Demos | Mean acc | Prompt tokens | FLOPs / item | Cells won |
| --- | --- | --- | --- | --- |
| **0** | **0.720** | 98 | **9.7e10** | **7 / 14** |
| 2 | 0.674 | 221 | 2.2e11 | 1 / 14 |
| 4 | 0.704 | 311 | 3.1e11 | 4 / 14 |
| 8 | 0.684 | 477 | 4.7e11 | 1 / 14 |
| 16 | 0.704 | 850 | 8.4e11 | 1 / 14 |

At 4-shot on clean `ag_news`, in-context label bias caused the model to predict
class 2 on 44/100 items against 25 true. Contextual calibration (`Scoring.CALIBRATED`)
helped at 4-shot (+0.023 on clean), but at 0-shot there is no prompt bias to
repair and calibration costs −0.033 (winning 4/16 headroom cells). The operating
point is therefore **0-shot** with `Scoring.SUM`.

### Scale check (`Qwen2.5-1.5B-Instruct`)

Three times the parameters removes most of the surface-shift loss on `ag_news`:
`case` −0.027, `homoglyph` −0.040, `spacing` +0.020, `transpose` −0.013,
`word_shuffle` −0.020. Only `diacritic` (−0.353) and `leet` (−0.227) still
degrade it substantially.

---

## Phase 1: Runtime verification and honest LoRA cost

From `bench/verify_runtime.py` on an NVIDIA A40 (`Qwen2.5-0.5B`, `bfloat16`,
LoRA `r=8`, `lr=1e-4`, 5 steps on `ag_news/leet/s4`):

| Check / Quantity | Measured |
| --- | --- |
| LoRA trainable parameters | 4,399,104 / 494,032,768 = **0.890%** (336 tensors) |
| Fresh adapter changes no score | Pass (B is zero-initialized) |
| Objective loss over 5 steps | 4.1974 → 3.6258 (−0.5715) |
| Revert bit-identical to baseline | Pass — **0 / 8** scores differ |
| Reverted adapter ≡ disabled adapter | Pass |
| Optimizer state leak (6 repeats) | Pass — **0 / 6** traces differ |
| Frozen score queue independence | Pass |
| FLOPs per LoRA step | **4.02 NT** (predicted 4NT) |
| Weight-gradient share of adapt FLOPs | **0.44%** |
| 5 LoRA steps vs. 1 frozen answer (FLOPs) | **10×** |
| 5 LoRA steps vs. 1 frozen answer (wall clock) | **13.5×** (550 ms vs. 41 ms) |

---

## Known limitations

- **Synthetic primary shift.** The graded corruption suite makes the severity
  axis possible, but it is surface corruption rather than a natural domain
  shift. A natural-shift external-validity check is still owed.
- **Re-encoding, not new knowledge.** Because the 0.5B model is largely
  indifferent to word order and markup and breaks along tokenizer fragmentation,
  any TTT gain measured here is about re-normalizing an unfamiliar surface
  encoding.
- **Bounded to small models.** `Qwen2.5-1.5B-Instruct` already shrugs off most
  of the suite; the 1.5B arm stays in the benchmark as the scale check.
- **Weak compute-matched frozen denominator.** Because extra demonstrations hurt
  the frozen model, Phase 4 is limited to prompt ensembling across the three
  templates. Overhead is always reported against the frozen model's cheapest
  0-shot baseline (9.7e10 FLOPs/item) so this is visible rather than hidden.
- **Cell size.** 150 items/cell is ±0.04 at one standard error; cell-level
  comparisons rely on paired per-item deltas (`paired_delta`).
