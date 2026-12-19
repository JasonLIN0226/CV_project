#!/bin/bash
#SBATCH --job-name=room-stochastic
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
study=room_supervised_continue_20261212
exec python scripts/aggregate_results/room_continue_stochastic.py \
    --work "$BM_SCRATCH/reproduction/room_feedback_20261211/glx" \
    --save "$BM_SCRATCH/reproduction/$study" --out "$BM_REPO/runs/$study"
