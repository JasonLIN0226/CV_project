#!/bin/bash
#SBATCH --job-name=mem0-native
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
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
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PIP_CACHE_DIR="$work/pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1
export XDG_CACHE_HOME="$work/cache" TORCH_HOME="$work/torch"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=40
export RMBENCH_PYTHON="${RMBENCH_PYTHON:-/scratch/$USER/miniconda3/envs/lerobot/bin/python3.10}"
mkdir -p "$work"
echo "$(date -Is) stage=$1 host=$(hostname) job=${SLURM_JOB_ID:?}"
case "$1" in
  prepare)
    df -h "$work"
    src="$BM_REPO/build/native_bench/rmbench.tar.gz"
    echo "b55afd1e86073cdab3857188e21aaba8a73021b94aa69038c2c75c0756bc2f3d  $src" | sha256sum -c -
    if [[ ! -e "$root" ]]; then
      stage="$work/source-$SLURM_JOB_ID"
      mkdir "$stage"
      tar -xzf "$src" --strip-components=1 -C "$stage"
      mv -T "$stage" "$root"
    fi
    "$RMBENCH_PYTHON" -m scripts.evaluate.native_rmbench_fifo --root "$root" --cache "$cache" --task swap_blocks --checkpoint "$checkpoint"
    "$RMBENCH_PYTHON" -m venv "$work/download-env"
    "$work/download-env/bin/python" -m pip install -q 'huggingface_hub==0.36.0'
    "$work/download-env/bin/python" - <<'PY'
from huggingface_hub import get_hf_file_metadata, hf_hub_url
for dataset, name in [("cvml-nus/assembly101", "TSM_features/C10095_rgb.zip")]:
    try:
        x = get_hf_file_metadata(hf_hub_url(dataset, name, repo_type="dataset"))
        print("Authorized dataset available", dataset, x.size)
    except Exception as error:
        print(dataset, type(error).__name__, getattr(getattr(error, "response", None), "status_code", None))
PY
    ;;
  assets)
    exec "$work/download-env/bin/python" -m scripts.evaluate.native_rmbench_assets --root "$root" --checkpoint "$checkpoint"
    ;;
  weights)
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
    exec "$RMBENCH_PYTHON" -m scripts.evaluate.native_mem0_checkpoint --root "$root" \
      --checkpoint "$checkpoint" --config "$cache/deploy_policy.yml" \
      --out "$BM_REPO/runs/original_benchmarks_20261214/trained_bank_$SLURM_JOB_ID.json"
    ;;
  compiler)
    nvcc="$work/rm-build/cuda-12.4/bin/nvcc"
    check="$work/rm-build/check-compiler-$SLURM_JOB_ID"
    printf '%s\n' '#include <cuda_runtime.h>' '__global__ void f() {}' > "$check.cu"
    if "$nvcc" -arch=sm_89 -c "$check.cu" -o "$check.o"; then
      echo "Default host compiler passed."
      exit 0
    fi
    export CONDA_PKGS_DIRS="$work/rm-cache/conda"
    if [[ ! -x "$work/gcc/bin/x86_64-conda-linux-gnu-g++" ]]; then
      "$(dirname "$BM_CONDA_SH")/../../bin/conda" create -y -p "$work/gcc" --override-channels -c conda-forge gxx_linux-64=12
    fi
    "$nvcc" -ccbin "$work/gcc/bin/x86_64-conda-linux-gnu-g++" -arch=sm_89 -c "$check.cu" -o "$check.o"
    echo "CUDA host compiler passed with isolated GCC 12."
    ;;
  env|compile)
    export MAX_JOBS="${MAX_JOBS:-4}"
    expected=ready
    if [[ "$1" == compile ]]; then
      export RMBENCH_BUILD_ONLY=1
      expected=compiled
    fi
    export XDG_RUNTIME_DIR="${SLURM_TMPDIR:-$work}/xdg-$SLURM_JOB_ID"
    mkdir -pm 700 "$XDG_RUNTIME_DIR"
    export PATH="$BM_SCRATCH/reproduction/room_rearrangement/vulkan-tools/bin:$PATH"
    installer="$work/installer-$SLURM_JOB_ID.sh"
    cp torch/native_rmbench_env.sh "$installer"
    bash "$installer" "$work"
    test -s "$work/rm-receipts/$SLURM_JOB_ID/$expected"
    ;;
  fifo|selector|stability)
    if [[ -n "${RM_READY_JOB:-}" ]]; then
      [[ "$RM_READY_JOB" =~ ^[0-9]+$ ]] || exit 2
      test -s "$work/rm-receipts/$RM_READY_JOB/ready" || { echo "Missing GPU and renderer checks"; exit 1; }
    fi
    source "$work/env/activate_rmbench.sh"
    export LD_LIBRARY_PATH="$work/graphics/lib:${LD_LIBRARY_PATH:-}"
    export XDG_RUNTIME_DIR="${SLURM_TMPDIR:-$work}/xdg-$SLURM_JOB_ID"
    mkdir -pm 700 "$XDG_RUNTIME_DIR"
    export PATH="$BM_SCRATCH/reproduction/room_rearrangement/vulkan-tools/bin:$PATH"
    if [[ "$1" == stability ]]; then
      output="$work/stability-$SLURM_JOB_ID"
      python -m scripts.evaluate.native_rmbench_stability --root "$root" --cache "$cache" --out "$output"
      test -s "$output/manifest.json"
      test -s "$output/manifest.sha256"
      receipt="$BM_REPO/runs/original_benchmarks_20261214/stability/$SLURM_JOB_ID"
      mkdir -p "$receipt"
      cp "$output"/{manifest.json,manifest.sha256} "$receipt/"
      exit 0
    fi
    tasks=(swap_blocks put_back_block rearrange_blocks swap_T observe_and_pickup)
    task=${tasks[${SLURM_ARRAY_TASK_ID:-0}]}
    series="${RM_SERIES:-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}"
    [[ "$series" =~ ^[0-9]+$ ]] || exit 2
    out="$work/$1/$series"
    extra=()
    if [[ "$1" == selector ]]; then
      [[ "${RM_TRAIN_JOB:?}" =~ ^[0-9]+$ ]] || exit 2
      path="$work/selector-$RM_TRAIN_JOB/selector.pt"
      sha256sum -c "$BM_REPO/runs/original_benchmarks_20261214/train/$RM_TRAIN_JOB/selector.sha256"
      extra=(--selector "$path")
    fi
    launcher=scripts.evaluate.native_rmbench_fifo
    if [[ "$task" == observe_and_pickup && -n "${RM_STABILITY_JOB:-}" ]]; then
      [[ "$RM_STABILITY_JOB" =~ ^[0-9]+$ && "${RM_FIXED_SEEDS:-}" == 1 ]] || exit 2
      launcher=scripts.evaluate.native_rmbench_stable_pickup
      out="$out/stable_pickup/$RM_STABILITY_JOB"
      extra+=(--manifest "$work/stability-$RM_STABILITY_JOB/manifest.json")
    elif [[ "$task" == observe_and_pickup && "${RM_PICKUP_REPLAY:-0}" == 1 ]]; then
      [[ "${RM_FIXED_SEEDS:-}" == 1 ]] || exit 2
      launcher=scripts.evaluate.native_rmbench_pickup
      out="$out/pickup_replay"
    fi
    python -m "$launcher" --root "$root" --cache "$cache" --checkpoint "$checkpoint" --task "$task" --out "$out" --execute "${extra[@]}"
    receipt="$BM_REPO/runs/original_benchmarks_20261214/$1/$series/$task"
    if [[ "$task" == observe_and_pickup && -n "${RM_STABILITY_JOB:-}" ]]; then
      receipt="$BM_REPO/runs/original_benchmarks_20261214/$1/$series/stable_pickup/$RM_STABILITY_JOB/$task"
    fi
    mkdir -p "$receipt"
    cp "$out/$task"/{identity.json,command.json,eval_log.txt,deployment.json} "$receipt/"
    ;;
  progress)
    [[ "${RM_SERIES:?}" =~ ^[0-9]+$ && "${RM_FIFO_SERIES:?}" =~ ^[0-9]+$ ]] || exit 2
    [[ -z "${RM_STABILITY_JOB:-}" || "$RM_STABILITY_JOB" =~ ^[0-9]+$ ]] || exit 2
    "$RMBENCH_PYTHON" -B - "$work" "$RM_FIFO_SERIES" "$RM_SERIES" "$cache" <<'PY'
import json
import os
import sys
from pathlib import Path
from scripts.aggregate_results.native_rmbench import TASKS, audit
from scripts.evaluate.native_rmbench_resume import _load
from scripts.evaluate.native_rmbench_trace import compare_traces

root, base, sel, cache = sys.argv[1:]
published, _ = audit(Path(cache))
invalid = []
for task in TASKS:
    traces = []
    schedule = list(published[task])
    stable = task == "observe_and_pickup" and os.getenv("RM_STABILITY_JOB")
    if stable:
        from scripts.evaluate.native_rmbench_stable_pickup import binding
        manifest, _ = binding(Path(root)/f"stability-{stable}"/"manifest.json", schedule)
        schedule = manifest["seeds"]
    for arm, series in (("fifo", base), ("selector", sel)):
        p = Path(root)/arm/series/task
        if stable:
            p = p.parent/"stable_pickup"/stable/task
        elif task == "observe_and_pickup" and (p.parent/"pickup_replay").is_dir():
            p = p.parent/"pickup_replay"/task
        if not (p/"prefix.json").exists():
            continue
        profile = json.loads((p/"identity.json").read_text())
        if profile["seeds"] != schedule or profile["task"] != task:
            raise ValueError("Reset protocol changed")
        a = _load(p, profile)["audit"]
        t = a["trace"]
        traces.append(t)
        print(task, arm, len(t["episodes"]), "accepted", "GPU", a["device"],
              "actions", a["predict_action"]["calls"], "exceptions", a.get("exceptions", 0),
              "local expert passed", sum(r["feasible"] for r in a.get("expert_replay", [])))
        for head in ("predict", "predict_action"):
            print(head, a[head]["input_dtypes"], a[head]["parameter_dtype"], "cast", a[head]["cast"])
    if len(traces) == 2:
        n = min(len(t["episodes"]) for t in traces)
        checked = compare_traces(*(dict(t, episodes=t["episodes"][:n]) for t in traces),
                                 expected_seeds=schedule[:n])
        print(task, n, "paired resets", checked["ok"], "max action difference",
              checked["max_abs_action_delta"], "warnings", len(checked["warnings"]))
        invalid.extend(checked["mismatches"][:2])
if invalid:
    raise SystemExit(str(invalid))
PY
    ;;
  aggregate)
    [[ "${RM_SERIES:?}" =~ ^[0-9]+$ ]] || exit 2
    base="$BM_REPO/runs/original_benchmarks_20261214/fifo/$RM_SERIES"
    exec "$RMBENCH_PYTHON" -m scripts.aggregate_results.native_rmbench --rerun "$base" --out "$base/report"
    ;;
  paired-stable)
    [[ "${RM_SERIES:?}" =~ ^[0-9]+$ && "${RM_FIFO_SERIES:?}" =~ ^[0-9]+$ && "${RM_STABILITY_JOB:?}" =~ ^[0-9]+$ ]] || exit 2
    report="$BM_REPO/runs/original_benchmarks_20261214"
    base="$report/fifo/$RM_FIFO_SERIES"
    learned="$report/selector/$RM_SERIES"
    subtree="stable_pickup/$RM_STABILITY_JOB/observe_and_pickup"
    for task in swap_blocks put_back_block rearrange_blocks swap_T; do
      cp "$work/fifo/$RM_FIFO_SERIES/$task/identity.json" "$base/$task/"
      cp "$work/selector/$RM_SERIES/$task/identity.json" "$learned/$task/"
    done
    exec "$RMBENCH_PYTHON" -B -m scripts.aggregate_results.native_rmbench_stable \
      --rerun "$base" --candidate "$learned" --pickup-rerun "$base/$subtree" --pickup-candidate "$learned/$subtree" \
      --manifest "$work/stability-$RM_STABILITY_JOB/manifest.json" \
      --out "$report/paired/$RM_SERIES/stable-$RM_STABILITY_JOB"
    ;;
  paired)
    [[ "${RM_SERIES:?}" =~ ^[0-9]+$ && "${RM_FIFO_SERIES:?}" =~ ^[0-9]+$ ]] || exit 2
    report="$BM_REPO/runs/original_benchmarks_20261214"
    exec "$RMBENCH_PYTHON" -m scripts.aggregate_results.native_rmbench \
      --rerun "$report/fifo/$RM_FIFO_SERIES" --candidate "$report/selector/$RM_SERIES" \
      --out "$report/paired/$RM_SERIES"
    ;;
  *) echo "Unknown stage $1" >&2; exit 2 ;;
esac
