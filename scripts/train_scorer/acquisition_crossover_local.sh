#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
export PYTORCH_ENABLE_MPS_FALLBACK=0
python_bin="${A6_PYTHON:-$HOME/miniconda3/envs/pretrain/bin/python}"
case "${1:?}" in
    check) exec "$python_bin" tests/pusht/test_acquisition_local.py "${@:2}" ;;
    fit) exec "$python_bin" scripts/train_scorer/acquisition_crossover_local.py "${@:2}" ;;
    report) exec "$python_bin" scripts/aggregate_results/acquisition_crossover_local.py "${@:2}" ;;
    check-report) exec "$python_bin" tests/pusht/test_acquisition_local_report.py ;;
    *) exit 2 ;;
esac
