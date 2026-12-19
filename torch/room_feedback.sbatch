#!/bin/bash
#SBATCH --job-name=room-feedback
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
cache="$BM_SCRATCH/reproduction/room_rearrangement"
study="$BM_SCRATCH/reproduction/room_feedback_20261211"
work="${ROOM_FEEDBACK_WORK:-$study}"
out="$BM_REPO/runs/room_feedback_20261211"
mkdir -p "$work" "$out"
if [[ $1 == reprice ]]; then
    exec python scripts/train_scorer/room_feedback_reprice.py --work "$work" --out "$out" --index "${SLURM_ARRAY_TASK_ID:?}"
fi
if [[ $1 == train ]]; then
    fit=()
    if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then fit+=(--fit-index "$SLURM_ARRAY_TASK_ID"); fi
    exec python scripts/train_scorer/room_feedback.py --work "$work" --out "$out" "${fit[@]}"
fi
if [[ $1 == deploy ]]; then python scripts/train_scorer/room_feedback.py --work "$work" --out "$out" --assemble; fi
export PATH="$cache/vulkan-tools/bin:$PATH" XDG_RUNTIME_DIR="${SLURM_TMPDIR:-$work}/xdg-${SLURM_JOB_ID:?}"
mkdir -m 700 -p "$XDG_RUNTIME_DIR"
export XDG_CONFIG_HOME="$XDG_RUNTIME_DIR/config"
mkdir -m 700 -p "$XDG_CONFIG_HOME"
extra=()
if [[ $1 == collect && -n ${ROOM_FEEDBACK_SHARDS:-} ]]; then
    extra+=(--shards "$ROOM_FEEDBACK_SHARDS" --shard "${SLURM_ARRAY_TASK_ID:?}")
fi
cmd=("$cache/env/bin/python" scripts/evaluate/room_feedback_collect.py "$1" --cache "$cache" --work "$work" --out "$out" "${extra[@]}")
if [[ ${ROOM_FEEDBACK_RENDERER:-cloud} == glx ]]; then
    export ROOM_FEEDBACK_GRAPHICS="$study/graphics"
    exec bash torch/room_feedback_xvfb.sh "${cmd[@]}"
fi
exec "${cmd[@]}"
