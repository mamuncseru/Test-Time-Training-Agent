# Tutorials

Four hands-on walkthroughs covering the shift suite, the contracts, honest
compute accounting, and paired analysis. Every snippet runs on CPU with
`PYTHONPATH=src` and needs no GPU.

| # | Tutorial | What you will run | Time |
| --- | --- | --- | --- |
| 01 | [Meet the graded shift suite](shift-suite.md) | Inspect all five corruption families, deterministic BLAKE2b seeding, and the 90-cell layout | 10 min |
| 02 | [Isolation and bit-exact revert](contracts-and-revert.md) | Inspect `UnlabeledItem`, attach an adapter on `MockHost`, adapt, and verify bit-exact revert | 10 min |
| 03 | [Honest LoRA FLOP accounting](call-ledger.md) | Compare LoRA (4.02 NT) against full fine-tuning (6.06 NT) in `CallLedger` | 10 min |
| 04 | [Scoring, calibration, and paired deltas](scoring-and-analysis.md) | Score cells, compare `SUM` vs. `CALIBRATED`, and compute paired bootstrap CIs and recovery | 15 min |

All tutorials assume you are in the repository root with `PYTHONPATH=src` and
have `ag_news` and `sst2` cached locally in `~/.cache/huggingface/hub` (or
`TTT_HF_HUB`).
