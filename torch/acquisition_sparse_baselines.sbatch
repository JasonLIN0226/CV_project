#!/bin/bash
#SBATCH --job-name=a6-weights
#SBATCH --output=runs/acquisition_sparse_20261214/controls-%j.log
#SBATCH --time=00:03:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python scripts/prepare_data/acquisition_sparse_baselines.py
