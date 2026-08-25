#!/bin/bash
#SBATCH --job-name=ttt_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --output=bench/sweep_%j.log
#SBATCH --error=bench/sweep_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "node=$(hostname) job=${SLURM_JOB_ID:-none} $(date)"

# Question (iii): how many demonstrations, and which template. Decided once on
# a representative slice — clean, a mid orthographic shift, and the two
# extremes of the fragmentation axis — then frozen for every arm.
SLICE="--bases ag_news sst2 --shifts leet diacritic word_shuffle --severities 2 4 --n 100"
for D in 0 2 4 8 16; do
  echo "### demos=$D"
  python3 bench/probe.py --model Qwen/Qwen2.5-0.5B --demos $D $SLICE \
      --out runs/sweep_demos${D}_${SLURM_JOB_ID}
done
for TPL in topic section terse; do
  echo "### template=$TPL (ag_news only)"
  python3 bench/probe.py --model Qwen/Qwen2.5-0.5B --demos 4 --template $TPL \
      --bases ag_news --shifts leet diacritic word_shuffle --severities 2 4 --n 100 \
      --out runs/sweep_tpl_${TPL}_${SLURM_JOB_ID}
done
