#!/bin/bash
#SBATCH --job-name=room-online
#SBATCH --cpus-per-task=3
#SBATCH --mem=10G
#SBATCH --time=00:35:00
#SBATCH --output=runs/roadmap_20261212/online-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export PYTHONPATH="$BM_REPO/src:$BM_REPO:$BM_REPO/scripts/evaluate" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
cache="$BM_SCRATCH/reproduction/room_rearrangement"
study="$BM_SCRATCH/reproduction/room_feedback_20261211"
dest="$BM_REPO/runs/roadmap_20261212"
work="$study/glx"
py="$cache/env/bin/python"
if [[ $1 == report ]]; then
    exec python scripts/aggregate_results/room_online_roadmap.py --out "$dest" --array "$2"
fi
export ROOM_FEEDBACK_RENDERER=glx ROOM_FEEDBACK_GRAPHICS="$study/graphics"
export PATH="$cache/vulkan-tools/bin:$PATH"
export XDG_RUNTIME_DIR="${SLURM_TMPDIR:-/tmp}/xdg-room-${SLURM_JOB_ID:?}"
export XDG_CONFIG_HOME="$XDG_RUNTIME_DIR/config"
mkdir -m 700 -p "$XDG_RUNTIME_DIR" "$XDG_CONFIG_HOME"
if [[ $1 == check ]]; then
    "$py" - "$work" <<'PY'
import sys
from pathlib import Path
import torch
from scripts.train_scorer import room_exact_dp as dp
from scripts.train_scorer import room_feedback as h
from room_feedback_collect import THOR_COMMIT
print(torch.__version__, THOR_COMMIT)
work = Path(sys.argv[1])
for seed in h.SEEDS:
    ck = torch.load(work / 'fits/open' / f'seed_{seed}' / 'models.pt', map_location='cpu', weights_only=True)
    h.SiteReader().load_state_dict(ck['reader'])
    dp.selector(49, seed, ck['selectors']['terminal'])
for room in [*range(1, 17), *range(21, 26)]:
    for ext in ['json', 'npz']:
        assert (work / 'open' / f'FloorPlan{room}.{ext}').is_file()
print('Model and development assets present')
PY
    exec bash torch/room_feedback_xvfb.sh "$py" scripts/evaluate/room_feedback_collect.py probe \
        --work "$work" --cache "$cache" --out "$dest"
fi
[[ $1 == run || $1 == test ]] || exit 2
exec bash torch/room_feedback_xvfb.sh "$py" scripts/evaluate/room_online_roadmap.py "$1" \
    --out "$dest" --work "$work" --cache "$cache" --index "${SLURM_ARRAY_TASK_ID:-0}"
