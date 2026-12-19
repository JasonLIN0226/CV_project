#!/bin/bash
#SBATCH --job-name=a6-sparse
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=runs/acquisition_sparse_20261214/fit-%A-%a.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec python scripts/train_scorer/acquisition_sparse_run.py --work "$BM_SCRATCH/reproduction" \
    --out "$BM_REPO/runs/acquisition_sparse_20261214" --task "${SLURM_ARRAY_TASK_ID:?}"
