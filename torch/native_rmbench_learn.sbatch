#!/bin/bash
#SBATCH --job-name=mem0-learn
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=runs/original_benchmarks_20261214/%x-%A_%a.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source torch/cluster.sh
set -u
work="$BM_SCRATCH/reproduction/rmbench_m1_20261214"
root="$work/RMBench"
cache="$BM_REPO/build/native_bench/released"
checkpoint="$work/m1_mix_final_step50000.pt"
report="$BM_REPO/runs/original_benchmarks_20261214"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PIP_CACHE_DIR="$work/pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=40
export TOKENIZERS_PARALLELISM=false
echo "$(date -Is) stage=$1 host=$(hostname) job=${SLURM_JOB_ID:?}"
if [[ "$1" == demo-env || "$1" == demos || "$1" == objects ]]; then
    dpy="$work/download-env/bin/python"
    if [[ "$1" == objects ]]; then
        exec "$dpy" -B -u -m scripts.evaluate.native_rmbench_extra_assets --root "$root"
    fi
    if [[ "$1" == demo-env ]]; then
        "$dpy" -m pip install --only-binary :all: numpy==2.2.6 pyarrow==22.0.0 av==15.1.0 Pillow==11.3.0
        "$dpy" -m pip check
    else
        exec "$dpy" -m scripts.evaluate.native_rmbench_demos --out "$work/demos"
    fi
    exit 0
fi
if [[ "$1" == graphics ]]; then
    export CONDA_PKGS_DIRS="$work/rm-cache/conda"
    "$(dirname "$BM_CONDA_SH")/../../bin/conda" create -y -p "$work/graphics" --override-channels -c conda-forge \
       libgl libegl libglib xorg-libxrender xorg-libxext xorg-libx11 libxkbcommon libvulkan-loader
    test -e "$work/graphics/lib/libGL.so.1"
    set -- imports
fi
source "$work/env/activate_rmbench.sh"
export LD_LIBRARY_PATH="$work/graphics/lib:${LD_LIBRARY_PATH:-}"
export XDG_RUNTIME_DIR="${SLURM_TMPDIR:-$work}/xdg-$SLURM_JOB_ID"
mkdir -pm 700 "$XDG_RUNTIME_DIR"
export PATH="$BM_SCRATCH/reproduction/room_rearrangement/vulkan-tools/bin:$PATH"
export PYTHONPATH="$BM_REPO:$BM_REPO/src:$root:$root/policy:$root/policy/Mem-0:$root/description/utils"
export HF_HUB_OFFLINE=1
common=(--root "$root" --cache "$cache" --checkpoint "$checkpoint")
case "$1" in
  dependencies)
    python -m pip install --disable-pip-version-check "rich==13.9.4"
    python -m pip check
    python -c 'import rich.logging; from source.training.utils.trainer_tools import resize_images'
    ;;
  imports)
    cd "$root"
    python - <<'PY'
import importlib, traceback, torch
errors = []
for name in ("flash_attn","pytorch3d.ops","curobo.curobolib.geom_cu","sapien.core",
             "envs.observe_and_pickup","envs.put_back_block","envs.rearrange_blocks",
             "envs.swap_T","envs.swap_blocks","Mem-0","generate_episode_instructions"):
    try:
        importlib.import_module(name)
        print("imported", name)
    except Exception as error:
        traceback.print_exc()
        errors.append((name, str(error)))
if errors:
    raise SystemExit(str(errors))
PY
    ;;
  features)
    exec python -m scripts.evaluate.native_rmbench_features "${common[@]}" --demos "$work/demos" \
        --out "$work/features" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "${SLURM_ARRAY_TASK_COUNT:-1}"
    ;;
  train)
    out="$work/selector-$SLURM_JOB_ID"
    python -m scripts.train_scorer.native_rmbench_selector "${common[@]}" --features "$work/features" \
        --out "$out" --seed 17 --epochs 5 --paths 4
    test -s "$out/selector.pt"
    mkdir -p "$report/train/$SLURM_JOB_ID"
    cp "$out"/*.json "$report/train/$SLURM_JOB_ID/"
    sha256sum "$out/selector.pt" > "$report/train/$SLURM_JOB_ID/selector.sha256"
    ;;
  *) echo "Unknown stage $1" >&2; exit 2 ;;
esac
