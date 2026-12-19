#!/bin/bash
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
export PYTHONPATH="$BM_REPO/src:$BM_REPO:$BM_REPO/src/bounded_memory/environments/pusht"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONNOUSERSITE=1
versions=(v5b v5c)
v=${versions[${SLURM_ARRAY_TASK_ID:-0}]}
study=optimization_pusht_20261212
args=(--version "$v" --data "$BM_SCRATCH/pusht" --work "$BM_SCRATCH/reproduction/$study/$v" --report "$BM_REPO/runs/$study/$v")
if [[ "$1" == replay ]]; then
    exec "$BM_SCRATCH/reproduction/physical_qualification_20261212/env/bin/python" scripts/prepare_data/optimization_pusht_delay.py "${args[@]}" --workers "$SLURM_CPUS_PER_TASK" "${@:2}"
fi
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
export HF_HUB_OFFLINE=1
exec python scripts/encode/optimization_pusht_delay.py "${args[@]}"
