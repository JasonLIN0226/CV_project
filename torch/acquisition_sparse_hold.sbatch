#!/bin/bash
#SBATCH --job-name=a6-extra
#SBATCH --output=runs/acquisition_sparse_20261214/encode-%j.log
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
export PYTHONPATH="$BM_REPO/src:$BM_REPO:$BM_REPO/src/bounded_memory/environments/pusht"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
exec python scripts/encode/acquisition_sparse_hold.py
