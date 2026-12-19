#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
export PYTORCH_ENABLE_MPS_FALLBACK=0
python_bin="${A6_PYTHON:-$HOME/miniconda3/envs/pretrain/bin/python}"
script=scripts/train_scorer/acquisition_delay_local
case "${1:?}" in
    prepare|check|fit) exec "$python_bin" "$script.py" "$1" ;;
    score) exec "$python_bin" "${script}_score.py" ;;
    run)
        for stage in prepare check fit score; do
            bash "$script.sh" "$stage"
        done ;;
    *) exit 2 ;;
esac
