#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=0
python_bin="$HOME/miniconda3/envs/pretrain/bin/python"
for task in "$@"; do
    date
    "$python_bin" scripts/train_scorer/acquisition_learned_mac.py --task "$task"
done
date
