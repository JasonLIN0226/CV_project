#!/bin/bash
#SBATCH --job-name=ad-redundancy
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
exec python scripts/aggregate_results/acquisition_delay_redundancy.py --work "$BM_SCRATCH/reproduction" \
    --out "$BM_REPO/runs/acquisition_delay_20261213" "$@"
