# Running on a GPU cluster

The core scripts (`bench/probe.py`, `bench/verify_runtime.py`) run on any
single-GPU machine with PyTorch and CUDA. The Slurm wrappers (`bench/probe.sh`,
`bench/sweep.sh`) and offline path resolver (`src/ttt/backends/paths.py`) were
written for a shared Slurm cluster whose compute nodes have **no outbound
network access**.

Everything below that mentions Slurm partitions or node names is site-specific
to that cluster; adapt the `#SBATCH` directives to your own scheduler.

---

## Offline model and dataset loading

Two things break inside a network-less compute job if you rely on defaults:

1. **Datasets:** `datasets.load_dataset("ag_news")` tries to contact the Hub
   even when files are cached. `src/ttt/shift/datasets.py` reads the cached
   parquet files directly via `pandas.read_parquet` under `TTT_HF_HUB`
   (default `~/.cache/huggingface/hub`).
2. **Tokenizers and models:** On `transformers 4.57`,
   `AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")` can still trigger a Hub
   API call even with `HF_HUB_OFFLINE=1`. `src/ttt/backends/paths.py::resolve()`
   resolves the model ID to its local snapshot directory
   (`models--Qwen--Qwen2.5-0.5B/snapshots/<rev>/`) and passes that directory
   path to `from_pretrained()`.

Check whether all expected models are in your local cache before submitting a
job:

```bash
PYTHONPATH=src python3 -c "from ttt.backends.paths import missing; print(missing())"
```

An empty list `[]` means `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-0.5B-Instruct`,
`Qwen/Qwen2.5-1.5B-Instruct`, and `sentence-transformers/all-MiniLM-L6-v2` are
all cached locally.

## Heterogeneous GPU partitions and `bfloat16`

`HFHost` (`src/ttt/backends/hf.py`) defaults to `dtype="auto"`, which selects:

- `bfloat16` if `torch.cuda.is_bf16_supported()` (Ampere / sm_80+ such as A40),
- `float16` on Volta/Turing (sm_70–75),
- `float32` on older GPUs or CPU.

Asking for `bfloat16` on pre-Ampere cards fails deep inside cuBLAS with
`CUBLAS_STATUS_NOT_SUPPORTED`. On a heterogeneous Slurm partition, request the
Ampere card explicitly by name (e.g. `#SBATCH --gres=gpu:a40:1`).

## Submitting jobs with the Slurm wrappers

```bash
# Phase 0b: full 90-cell frozen probe at 0-shot
sbatch bench/probe.sh --model Qwen/Qwen2.5-0.5B --demos 0 --n 150

# Phase 0b: scale check
sbatch bench/probe.sh --model Qwen/Qwen2.5-1.5B-Instruct --demos 0 --n 150

# Phase 0b: demonstration count (0/2/4/8/16) and template sweeps
sbatch bench/sweep.sh

# Phase 1: LoRA attach / adapt / bit-exact revert verification
TTT_SCRIPT=bench/verify_runtime.py sbatch bench/probe.sh
```

Both wrappers export `HF_HUB_OFFLINE=1` and `TOKENIZERS_PARALLELISM=false`, and
write logs to `bench/probe_<jobid>.log` or `bench/sweep_<jobid>.log` (both
git-ignored).
