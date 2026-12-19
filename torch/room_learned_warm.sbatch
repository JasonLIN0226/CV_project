#!/bin/bash
#SBATCH --job-name=room-warm
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
work="${ROOM_FEEDBACK_WORK:-$BM_SCRATCH/reproduction/room_feedback_20261211/glx}"
arms=(imitation reinforce)
i=${SLURM_ARRAY_TASK_ID:?}
arm=${arms[i/6]}
study="room_learned_comparison_20261212/${arm}_warm"
exec python "scripts/train_scorer/room_dp_$arm.py" --work "$work" --out "$BM_REPO/runs/$study" --save "$BM_SCRATCH/reproduction/$study" --index "$((i%6))" --start warm
