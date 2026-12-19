#!/bin/bash
#SBATCH --job-name=room-credit
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
work="$BM_SCRATCH/reproduction/room_feedback_20261211/glx"
study=room_credit_estimators_20261212
out="$BM_REPO/runs/$study"
save="$BM_SCRATCH/reproduction/$study"
case "$1" in
  check) exec python tests/pusht/test_room_credit_estimators.py -v ;;
  fit) exec python scripts/train_scorer/room_credit_estimators.py --work "$work" --out "$out" --save "$save" --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  report) exec python scripts/aggregate_results/room_credit_estimators.py --out "$out" --save "$save" ;;
  *) exit 2 ;;
esac
