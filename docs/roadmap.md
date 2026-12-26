# Roadmap

The project is built in phases, and each phase's measurements are allowed to
change the design of the next. The full living plan, with every decision and
limitation, is
[`ROADMAP.md`](https://github.com/mamuncseru/Test-Time-Training-Agent/blob/main/ROADMAP.md)
in the repository.

| Phase | What | Status |
| --- | --- | --- |
| 0a | Scaffold, `CallLedger`, 90-cell graded shift suite, offline snapshot resolver | ✅ Done |
| 0b | Frozen probe across all 90 cells (`0.5B` + `1.5B`), demo &amp; template sweeps | ✅ Done (moved operating point to 0-shot) |
| 1 | `ModelHost` (`mock` / `hf`), LoRA attach/adapt/revert, `verify_runtime.py`, harness | ✅ Done (bit-exact revert verified on A40; resume still to add) |
| 2 | Five self-supervised adaptation objectives + label oracle ceiling | ⏳ Not started |
| 3 | Stability sweeps (`lr × steps`), collapse detection, guardrails | ⏳ Not started |
| 4 | Compute-matched frozen baselines (prompt ensembling + majority vote) | ⏳ Not started |
| 5 | Full held-out `test` benchmark: paired bootstrap CIs, gain-vs-cost curves | ⏳ Not started |
| 6 | Report generator (Markdown + HTML + JSON) from real traces and numbers | ⏳ Not started |

---

## Three things the early phases already caught

**`template` severity was non-monotone (Phase 0a).** The initial four framing
templates were ordered by how exotic they looked rather than by how much markup
they injected, giving injected character counts of 12 / 6 / 76 / 50 — severity 2
was milder than severity 1. The monotonicity test in `tests/test_corruptions.py`
caught it before any model ran.

**Demonstrations made the frozen model worse (Phase 0b).** The original plan was
to spend the compute-matched frozen baseline's FLOP budget on extra in-context
demonstrations. The sweep showed 0-shot beats 2-, 4-, 8-, and 16-shot (0.720 vs.
0.674–0.704) while costing 3.9× less, because k-shot prompts inject class bias.
The operating point moved to 0-shot, and Phase 4 was revised to use prompt
ensembling across the three templates while disclosing that the frozen arm has
few levers to spend extra FLOPs on.

**The per-token FLOP denominator double-counted training tokens (Phase 1).**
`Totals.tokens` sums token-passes across both forward and backward entries, so
dividing FLOPs by it misreported a 4.02 NT LoRA step as 2.01 NT. `CallLedger`
now tracks `tokens_fwd` explicitly and divides every per-token cost by it.

---

## What lands next (Phase 2)

Five self-supervised objectives built strictly from `UnlabeledItem` (and the
exempt label oracle as ceiling), evaluated separately before any are combined:

1. Causal-LM loss on the test input.
2. Span-infilling reconstruction.
3. Leave-one-out over in-context demonstrations (evaluated with its own matched
   k-shot frozen control).
4. Prediction-entropy minimization (paired with Phase 3 collapse monitoring).
5. Retrieval over the disjoint unlabeled shifted `pool` split.
