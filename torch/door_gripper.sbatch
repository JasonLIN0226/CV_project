#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --job-name=gripper-memory
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
work="$BM_SCRATCH/reproduction/door_memory_feasibility"
out="$BM_REPO/runs/door_gripper_20261210"
export PYTHONPATH="$BM_REPO/src" PYTHONNOUSERSITE=1 PYNPUT_BACKEND=dummy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_CACHE_DIR="$work/numba-cache"
export MUJOCO_GL=glfw PYTHONUNBUFFERED=1
mkdir -p "$out"
stage=${1:-grasp}
if [[ $stage == grasp ]]; then
    exec "$work/env/bin/python" scripts/evaluate/door_gripper_control.py --out "$out/grasp_development.json"
fi
mesa="$work/mesa"
export LD_LIBRARY_PATH="$mesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" LD_PRELOAD="$mesa/lib/libOSMesa.so"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
exec "$work/env/bin/python" scripts/evaluate/door_online_memory.py "$stage" --out "$out" --index "${SLURM_ARRAY_TASK_ID:-0}"
