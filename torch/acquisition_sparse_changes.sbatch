#!/bin/bash
#SBATCH --job-name=a6-changing
#SBATCH --output=runs/acquisition_sparse_20261214/changes-%A-%a.log
#SBATCH --array=0-11%8
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
export PYTHONPATH="$BM_REPO/src:$BM_REPO:$BM_REPO/src/bounded_memory/environments/pusht"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
exec python scripts/encode/acquisition_sparse_changes.py
