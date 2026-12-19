#!/bin/bash
#SBATCH --job-name=ro-g
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:20:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-3} OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
work="$BM_SCRATCH/reproduction/room_feedback_20261211/glx"
out="$BM_REPO/runs/roadmap_20261212"
case "$1" in
  export|report) exec python scripts/evaluate/room_vlm_replay.py "$1" --work "$work" --out "$out/vlm" ;;
  representation|aggregate|test|audit) exec python scripts/train_scorer/room_representation.py "$1" --work "$work" --out "$out" --save "$BM_SCRATCH/reproduction/roadmap_g" --index "${SLURM_ARRAY_TASK_ID:-0}" ;;
  *) exit 2 ;;
esac
