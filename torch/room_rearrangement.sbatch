#!/bin/bash
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --job-name=room-memory
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
work="$BM_SCRATCH/reproduction/room_rearrangement"
out="$BM_REPO/runs/room_rearrangement_20261211"
mkdir -p "$work" "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
stage=${1:-manifest}
if [[ $stage == manifest ]]; then
    exec python scripts/evaluate/room_rearrangement_manifest.py --cache "$work/data" --out "$out/manifest.json"
fi
if [[ $stage != views && $stage != detector && $stage != categories ]]; then
    echo "Expected manifest, views, detector or categories" >&2
    exit 2
fi
if [[ ! -x "$work/env/bin/python" ]]; then
    python -m venv --system-site-packages "$work/env"
fi
py="$work/env/bin/python"
export PIP_CACHE_DIR="$work/pip-cache"
export TORCH_HOME="$work/torch"
"$py" -m pip install --disable-pip-version-check --retries 1 --timeout 15 ai2thor==5.0.0
if ! "$py" -c 'import cv2' 2>/dev/null; then
    "$py" -m pip install --disable-pip-version-check --no-deps --force-reinstall opencv-python-headless==4.11.0.86
fi
export XDG_RUNTIME_DIR="${SLURM_TMPDIR:-$work}/xdg-${SLURM_JOB_ID:?}"
mkdir -m 700 -p "$XDG_RUNTIME_DIR"
if ! command -v vulkaninfo >/dev/null; then
    vktools="$work/vulkan-tools"
    if [[ ! -x "$vktools/bin/vulkaninfo" ]]; then
        CONDA_PKGS_DIRS="$work/conda-cache" conda create -y -p "$vktools" --override-channels -c conda-forge vulkan-tools
    fi
    export PATH="$vktools/bin:$PATH"
fi
extra=()
if [[ $stage == detector ]]; then extra+=(--detector); fi
if [[ $stage == categories ]]; then extra+=(--categories); fi
exec "$py" scripts/evaluate/room_rearrangement_views.py --cache "$work" --out "$out/$stage.json" "${extra[@]}"
