#!/bin/bash
#SBATCH --job-name=ttt_probe
#SBATCH --partition=gpu
# Only nedc_012 has A40s; the rest of the `gpu` partition is pre-Ampere and
# cannot do bfloat16. Ask for the card by name rather than by count.
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --output=bench/probe_%j.log
#SBATCH --error=bench/probe_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

# Compute nodes have no outbound network; every load goes through
# ttt.backends.paths.resolve(), which hands transformers a local directory.
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "node=$(hostname) job=${SLURM_JOB_ID:-none} $(date)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true

python3 "${TTT_SCRIPT:-bench/probe.py}" "$@"
