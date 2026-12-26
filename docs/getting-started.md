# Getting Started

This page takes you from a fresh clone to a verified test suite and your first
probe or contract check. The shift suite, ledger, mock host, and unit tests run
on CPU with no GPU.

!!! warning "Work in progress"
    Phases 0a, 0b, and 1 are done and verified on an A40: the 90-cell shift
    suite, the frozen probe that locked in the 0-shot operating point, and the
    LoRA adaptation runtime with bit-exact revert. Phases 2–6 (the five
    self-supervised objectives, stability guardrails, compute-matched baselines,
    and full held-out `test` benchmark) are not yet implemented. See the
    [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed on 3.11).
- Core CPU stack: `numpy`, `pyyaml`, `matplotlib`, `pandas`, `pyarrow`.
- Real `hf` backend (GPU): `torch >= 2.2`, `transformers >= 4.40`,
  `peft >= 0.10`, `datasets >= 2.18`, `huggingface_hub >= 0.20`.
- Cached base datasets in the local Hugging Face hub cache
  (`~/.cache/huggingface/hub` or `TTT_HF_HUB`): `ag_news` test parquet and
  `glue` (`sst2`) validation parquet.

## Install

```bash
git clone https://github.com/mamuncseru/Test-Time-Training-Agent.git
cd Test-Time-Training-Agent

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

There is no package to install. `pytest.ini` and `tests/conftest.py` (along
with the scripts in `bench/`) put `src/` on `sys.path` automatically. For your
own scripts or interactive Python sessions, set `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Run the test suite

```bash
pytest
```

With the base datasets cached locally, you should see **67 passed, 1 skipped**
in a few seconds:

```text
................................s...................................     [100%]
=========================== short test summary info ============================
SKIPPED [1] tests/test_isolation.py:57: objectives package lands in Phase 2
67 passed, 1 skipped in 3.70s
```

The single skipped test is the source-code scan for Phase 2 adaptation
objectives (`src/ttt/adapt/objectives/`), which activates automatically as soon
as that package is created.

Three test modules enforce the project's core contracts:

- `tests/test_isolation.py` verifies that `UnlabeledItem` has no `label` and no
  `clean_text` field, and guards against future objective modules reading either.
- `tests/test_adapt_runtime.py` checks attach, adapt, bit-exact revert,
  queue-order independence, and 4NT ledger billing on `MockHost`.
- `tests/test_hf_contract.py` checks (tokenizer-only, no GPU needed) that every
  verbalizer across all templates encodes to a single distinct token under both
  `Qwen/Qwen2.5-0.5B` and `Qwen/Qwen2.5-1.5B-Instruct`.

## Step 2: Run the Phase 0b frozen probe (GPU)

If you have a CUDA GPU and `Qwen/Qwen2.5-0.5B` in your local Hugging Face cache,
run the frozen probe at the locked-in 0-shot operating point:

```bash
python bench/probe.py --model Qwen/Qwen2.5-0.5B --demos 0 --n 150
```

This evaluates all 90 `(base × shift × severity)` cells on `val` and writes
`records.jsonl`, `cells.json`, and `ledger.json` under `runs/probe_.../`. On a
single NVIDIA A40, all 90 cells (13,500 records) finish in about 56 seconds.

To run a quick slice on one dataset and shift:

```bash
python bench/probe.py --model Qwen/Qwen2.5-0.5B --demos 0 \
  --bases ag_news --shifts leet word_shuffle --severities 2 4 --n 50
```

## Step 3: Verify the LoRA revert contract on real weights (GPU)

```bash
python bench/verify_runtime.py
```

This loads `Qwen/Qwen2.5-0.5B`, attaches a rank-8 LoRA adapter (0.890% of
parameters, 336 tensors), takes 5 causal-LM gradient steps on a shifted
`ag_news/leet/s4` item, verifies that scores change and loss drops, then reverts
and asserts bit-identical baseline scores, zero optimizer-state leak across 6
repeated adaptations, and ~4.02 NT FLOP accounting. It exits non-zero on any
failure.

---

## What next

- Follow the full pipeline in the [End-to-End Guide](end-to-end.md).
- Run the CPU-only [Tutorials](tutorials/index.md) to work directly with the
  shift suite, contracts, ledger, and analysis functions.
- Read [Concepts](concepts.md) for the three contracts and the fragmentation
  axis.
- Inspect the Phase 0b and Phase 1 numbers on the [Results](results.md) page.
