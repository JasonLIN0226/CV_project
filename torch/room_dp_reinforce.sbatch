#!/bin/bash
#SBATCH --job-name=room-rl
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
work="${ROOM_FEEDBACK_WORK:-$BM_SCRATCH/reproduction/room_feedback_20261211/glx}"
out="$BM_REPO/runs/room_learned_comparison_20261212/reinforce"
save="$BM_SCRATCH/reproduction/room_learned_comparison_20261212/reinforce"
[[ "${1:-fit}" == fit ]] || exit 2
exec python scripts/train_scorer/room_dp_reinforce.py --work "$work" --out "$out" --save "$save" --index "${SLURM_ARRAY_TASK_ID:?}"
