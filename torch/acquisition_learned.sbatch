#!/bin/bash
#SBATCH --job-name=acq-learned
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
args=(--work "$BM_SCRATCH/reproduction" --out "$BM_REPO/runs/acquisition_learned_20261213")
case "${1:?}" in
  pack) exec python scripts/prepare_data/acquisition_learned.py "${args[@]}" --source "$BM_SCRATCH/pusht" --task "${SLURM_ARRAY_TASK_ID:?}" ;;
  pafu|targets) exec python scripts/train_scorer/acquisition_learned.py "${args[@]}" --task "${SLURM_ARRAY_TASK_ID:?}" --arm "$1" ;;
  report) exec python scripts/aggregate_results/acquisition_learned.py "${args[@]}" "${@:2}" ;;
  *) exit 2 ;;
esac
