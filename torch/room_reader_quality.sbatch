#!/bin/bash
#SBATCH --job-name=room-quality
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
work="${ROOM_FEEDBACK_WORK:-$BM_SCRATCH/reproduction/room_feedback_20261211/glx}"
study=room_reader_quality_matched_20261212
extra=()
if [[ ${ROOM_ORDER:-} == numeric ]]; then
    study=room_reader_quality_20261212
    extra+=(--numeric-order)
fi
out="$BM_REPO/runs/$study"
case "${1:-fit}" in
  fit) exec python scripts/train_scorer/room_reader_quality.py --work "$work" --out "$out" --save "$BM_SCRATCH/reproduction/$study" --index "${SLURM_ARRAY_TASK_ID:?}" "${extra[@]}" ;;
  report) exec python scripts/aggregate_results/room_reader_quality.py --out "$out" ;;
  *) exit 2 ;;
esac
