#!/bin/bash
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source torch/cluster.sh
source "$BM_CONDA_SH"
case "$SLURM_JOB_PARTITION" in
    rtx6000*|b200*) conda activate "/scratch/$USER/miniconda3/envs/autoeval" ;;
    *) conda activate "$BM_CONDA_ENV" ;;
esac
export PYTHONPATH="$BM_REPO:$BM_REPO/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1
exec python scripts/train_scorer/independent_lewm.py
