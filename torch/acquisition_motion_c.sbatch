#!/bin/bash
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source torch/cluster.sh
source "$BM_CONDA_SH"
case "$SLURM_JOB_PARTITION" in
    rtx6000*|b200*) conda activate "${BM_RTX_CONDA_ENV:-/scratch/$USER/miniconda3/envs/autoeval}" ;;
    *) conda activate "$BM_CONDA_ENV" ;;
esac
set -u
export PYTHONPATH="$BM_REPO:$BM_REPO/src"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
run="$BM_SCRATCH/reproduction/acquisition_motion_20261212"
out="$BM_REPO/runs/acquisition_motion_20261212"
if [[ ! -d "$BM_MOTION_ROOT/motion-v2-20261031-deployment3" ]]; then
    export BM_MOTION_ROOT="$BM_SCRATCH/motion_v2_baselines_20261204/frozen"
fi
step2="$BM_MOTION_ROOT/motion-v2-20261031-deployment3/repo/results/motion_v2/v2_3_1/step2_gpu_attempt1"
root="$BM_SCRATCH/motion_v2_fresh/scenes"
stage="$1"
shift
case $stage in
    test) python -m pytest -q tests/motion_v2/test_acquisition_motion_c.py tests/motion_v2/test_acquisition_motion_eval.py ;;
    train) python scripts/train_scorer/acquisition_motion_c.py --run "$run" --out "$out" "$@" ;;
    score) python scripts/evaluate/acquisition_motion_c.py --run "$run" --out "$out" --step2 "$step2" --root "$root" "$@" ;;
    audit) python scripts/evaluate/acquisition_motion_audit.py --run "$run" --out "$out" --step2 "$step2" --root "$root" ;;
    *) exit 1 ;;
esac
