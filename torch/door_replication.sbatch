#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --job-name=panda-recheck
#SBATCH --output=runs/door_replication_20261212/job-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
work="$BM_SCRATCH/reproduction/door_memory_feasibility"
mesa="$work/mesa"
export PYTHONPATH="$BM_REPO/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYNPUT_BACKEND=dummy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_CACHE_DIR="$work/numba-cache"
export LD_LIBRARY_PATH="$mesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" LD_PRELOAD="$mesa/lib/libOSMesa.so"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$work/env/bin/python" scripts/evaluate/door_replication.py
