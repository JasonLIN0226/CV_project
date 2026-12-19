#!/bin/bash
#SBATCH --job-name=acq-delay-stage
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:06:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
exec python scripts/train_scorer/acquisition_delay_local_pack.py
