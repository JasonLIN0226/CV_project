#!/bin/bash
#SBATCH --job-name=room-density
#SBATCH --account=torch_pr_147_courant
#SBATCH --partition=cs
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
work="$BM_SCRATCH/reproduction/room_feedback_20261211/glx"
study=room_feedback_density_20261212
out="$BM_REPO/runs/$study"
save="$BM_SCRATCH/reproduction/$study"
case "$1" in
  check) exec python tests/pusht/test_room_feedback_density.py -v ;;
  fit) exec python scripts/train_scorer/room_feedback_density.py --work "$work" --out "$out" --save "$save" --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  report) exec python scripts/aggregate_results/room_feedback_density.py --out "$out" --save "$save" ;;
  *) exit 2 ;;
esac
