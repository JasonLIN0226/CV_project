#!/bin/bash
#SBATCH --job-name=room-dp-cal
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
work="${ROOM_FEEDBACK_WORK:-$BM_SCRATCH/reproduction/room_feedback_20261211/glx}"
out="$BM_REPO/runs/room_exact_dp_calibrated_20261212"
save="$BM_SCRATCH/reproduction/room_exact_dp_calibrated_20261212"
case "$1" in
  fit) exec python scripts/train_scorer/room_exact_dp_calibrated.py --work "$work" --out "$out" --save "$save" --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  report) exec python scripts/train_scorer/room_exact_dp_calibrated_report.py --out "$out" ;;
  *) exit 2 ;;
esac
