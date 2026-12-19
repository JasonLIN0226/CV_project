#!/bin/bash
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
export PYTHONPATH="$BM_REPO:$BM_REPO/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1
stage=$1
shift
case "$stage" in
    train|validation) exec python scripts/prepare_data/independent_lewm_native.py "$stage" ;;
    check) exec python scripts/train_scorer/independent_lewm_test.py ;;
    fit) exec python scripts/train_scorer/independent_lewm.py "$@" ;;
    evaluate) exec python scripts/evaluate/independent_lewm_native.py ;;
    *) exit 2 ;;
esac
