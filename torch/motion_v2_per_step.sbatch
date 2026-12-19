#!/bin/bash
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1
export PYTHONPATH="$BM_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -d "$BM_MOTION_ROOT/motion-v2-20261031-deployment3" ]]; then
    export BM_MOTION_ROOT="$BM_SCRATCH/motion_v2_baselines_20261204/frozen"
fi
run="$BM_SCRATCH/reproduction/motion_v2_per_step_20261210"
out="$BM_REPO/runs/motion_v2_per_step_20261210"
seeds=(17 29 43)
case "$1" in
    tables) python scripts/prepare_data/motion_v2_per_step.py --out "$run/earlier_tables" --shard "$SLURM_ARRAY_TASK_ID" --shards 16 ;;
    test) python -m pytest -q tests/motion_v2/test_per_step.py tests/motion_v2/test_exact_risk.py tests/motion_v2/test_deletion_cost_v2.py ;;
    train) python scripts/train_scorer/motion_v2_per_step.py train --seed "${seeds[$SLURM_ARRAY_TASK_ID]}" --run "$run" --out "$out" ;;
    evaluate) python scripts/train_scorer/motion_v2_per_step.py evaluate --run "$run" --out "$out" ;;
    test-credit) python -m pytest -q tests/motion_v2/test_continuation.py tests/motion_v2/test_per_step.py ;;
    fixed|compare-credit)
        out="$BM_REPO/runs/motion_v2_continuation_20261210"
        if [[ $1 == fixed ]]; then
            objectives=(final_only per_step)
            python scripts/train_scorer/motion_v2_continuation.py train --run "$run" --out "$out" \
                --objective "${objectives[$((SLURM_ARRAY_TASK_ID / 3))]}" --seed "${seeds[$((SLURM_ARRAY_TASK_ID % 3))]}"
        else
            python scripts/train_scorer/motion_v2_continuation.py evaluate --run "$run" --out "$out"
        fi ;;
    *) echo "unknown stage $1" >&2; exit 2 ;;
esac
