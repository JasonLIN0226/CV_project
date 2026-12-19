#!/bin/bash
#SBATCH --job-name=acq-warm
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
if [[ ${SLURM_JOB_PARTITION:-} == rtx6000* ]]; then
    conda activate "${BM_RTX_CONDA_ENV:-/scratch/$USER/miniconda3/envs/autoeval}"
else
    conda activate "$BM_CONDA_ENV"
fi
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
work="$BM_SCRATCH/reproduction"
out="$BM_REPO/runs/acquisition_warm_20261212"
case "${1:?}" in
  check) exec python scripts/train_scorer/acquisition_pusht_warm.py --work "$work" --check ;;
  fit) exec python scripts/train_scorer/acquisition_pusht_warm.py --work "$work" --out "$out" --task "${SLURM_ARRAY_TASK_ID:?}" ;;
  report) exec python scripts/aggregate_results/acquisition_pusht_warm.py --out "$out" ;;
  *) exit 2 ;;
esac
