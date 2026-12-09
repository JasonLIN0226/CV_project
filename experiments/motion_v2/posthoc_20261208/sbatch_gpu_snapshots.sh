#!/bin/bash
# 事后探索性分析，未预登记
#
# Motion v2 post-hoc plan 4.1 on one A100 (the plan allows 4.1 "in the CPU partition or in a GPU job").
# Why the GPU: 17925 trained the students on cuda:0 (torch 2.5.1+cu121, TF32 off, deterministic algorithms,
# CUBLAS_WORKSPACE_CONFIG=:4096:8).  A CPU re-run of the same recipe matches 17925 only at step 0 and drifts
# by up to 0.0097 in validation CE afterwards (local check, 2026-12-08), so the snapshots that the online
# evaluation uses are retrained here with the 17925 stack and compared with the 17925 histories.
#   1. snapshots.py --device cuda      18 set arms, snapshots at 0,25,...,300,500,1000     -> $out
#   2. check_reproduction.py --device cuda (CE vs 17925 histories, step-0 weights vs exported INIT .pt)
#   3. offline_metrics.py --device cuda (hidden parent types only as analysis masks)
#   4. SHA256SUMS of every output file
# Stops: Slurm (proctrack/cgroup) sends scancel/time-limit SIGTERM only to this batch shell, so each step runs in
# the background, the shell forwards SIGTERM to it and waits, starts no further step, and still writes the
# exit codes and SHA256SUMS.
# Submit (from an OOD/compute-node shell, never computing on a login node):
#   sbatch --parsable $repo/experiments/motion_v2/posthoc_20261208/sbatch_gpu_snapshots.sh
#SBATCH --job-name=mv2-posthoc-snap
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-snap-%j.stdout.log
#SBATCH --error=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-snap-%j.stderr.log

set -euo pipefail
set -o noclobber
: "${SLURM_JOB_ID:?must run inside a Slurm allocation (sbatch), never on a login node}"
export TZ=UTC PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8

root=/scratch/xy3257/motion-v2-20261208-posthoc
repo="$root/repo"
logs="$root/logs"
out="$root/${SNAP_OUT_NAME:-snapshots_gpu}"
py=/scratch/xy3257/motion-v2-20261031-deployment1/venv/bin/python
gpu17925=/scratch/xy3257/motion-v2-20261101-step34-deployment2/repo/results/motion_v2/step3_4_recovery1/gpu
labels="$gpu17925/labels"
students="$gpu17925/students"
code=experiments/motion_v2/posthoc_20261208
inventory="$repo/results/motion_v2/step3_4_recovery1/terminal_evidence/repo/results/motion_v2/step3_4_recovery1/gpu/artifact_sha256.json"
parent_types="$repo/results/motion_v2/posthoc_20261109/parent_types.json"
tag="$logs/job-$SLURM_JOB_ID"

# --- allocation guard: one A100 in the course account, on this host ------------------------------------
scontrol_bin=$(command -v scontrol || echo /opt/slurm/bin/scontrol)
allocation=$("$scontrol_bin" show job -o "$SLURM_JOB_ID")
printf '%s\n' "$allocation" > "$tag-scontrol-start.txt"
field() { printf '%s\n' "$allocation" | tr ' ' '\n' | awk -v key="$1" 'index($0, key "=") == 1 && !seen {print substr($0, length(key) + 2); seen = 1}'; }
node=$(field NodeList)
[[ "$(field JobState)" == RUNNING ]] || { echo "guard: JobState is not RUNNING" >&2; exit 2; }
[[ "$(field Account)" == csci_ga_2271-2026fa ]] || { echo "guard: wrong account" >&2; exit 2; }
[[ "$(field Partition)" == c12m85-a100-1 ]] || { echo "guard: wrong partition" >&2; exit 2; }
[[ "$node" == "$(hostname)" || "$node" == "$(hostname -s)" ]] || { echo "guard: NodeList $node is not this host" >&2; exit 2; }
[[ "$(field AllocTRES)" == *gres/gpu=1* ]] || { echo "guard: expected exactly one GPU" >&2; exit 2; }
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$tag-nvidia-smi.csv" 2>&1 || true

[[ ! -e "$out" ]] || { echo "refusing: $out already exists (outputs are never overwritten)" >&2; exit 2; }
for path in "$labels/train" "$labels/validation" "$students" "$inventory" "$parent_types" "$py"; do
  [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 2; }
done
cd "$repo"
git rev-parse HEAD > "$tag-git-head.txt"
git status --porcelain --untracked-files=all > "$tag-git-status.txt"
[[ ! -s "$tag-git-status.txt" ]] || { echo "refusing: $repo is not a clean clone" >&2; exit 2; }
sha256sum "$code"/*.py "$code"/*.sh experiments/motion_v2/step34_students.py > "$tag-code-sha256.txt"
"$py" -I -B -c 'import sys, numpy, torch; print(sys.version.split()[0], numpy.__version__, torch.__version__, torch.version.cuda, torch.cuda.is_available())' > "$tag-python.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-started-utc.txt"

jobtmp="$root/jobtmp-$SLURM_JOB_ID"
mkdir "$jobtmp"
export TMPDIR="$jobtmp" TMP="$jobtmp" TEMP="$jobtmp" XDG_CACHE_HOME="$jobtmp/cache" TORCH_HOME="$jobtmp/torch" CUDA_CACHE_PATH="$jobtmp/cuda-cache"

status=0
child=
stop_signal=
on_stop() {  # Slurm signals only this batch shell: forward the stop as SIGTERM to the running step, start no new one
  stop_signal=$1
  if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; fi
}
trap 'on_stop TERM' TERM
trap 'on_stop INT' INT
trap 'on_stop USR1' USR1
run_step() {  # run_step NAME COMMAND...; records the exit code, never skips the bookkeeping below
  local name=$1; shift
  if [[ -n "$stop_signal" ]]; then  # stopped before this step: not started, job status 6
    printf 'stopped %s\n' "$stop_signal" > "$tag-$name.exit"
    if [[ $status -eq 0 ]]; then status=6; fi
    return 0
  fi
  set +e
  "$@" >| >(tee "$tag-$name.log") 2>&1 &  # >| : the target is a pipe; noclobber would refuse /dev/fd/N
  child=$!
  wait "$child"
  local rc=$?
  while kill -0 "$child" 2>/dev/null; do  # wait returned early because a trapped signal arrived
    wait "$child"
    rc=$?
  done
  child=
  set -e
  printf '%s\n' "$rc" > "$tag-$name.exit"
  if [[ $rc -ne 0 && $status -eq 0 ]]; then status=$rc; fi
  return 0
}

run_step snapshots "$py" -I -B "$code/snapshots.py" --labels-dir "$labels" --students-dir "$students" \
  --inventory "$inventory" --out "$out" --device cuda
if [[ -f "$out/run_summary.json" ]]; then
  mkdir "$out/checks"
  run_step check_reproduction "$py" -I -B "$code/check_reproduction.py" --snapshots "$out" --labels-dir "$labels" \
    --students-dir "$students" --device cuda --out "$out/checks/check_reproduction.json"
  run_step offline_metrics "$py" -I -B "$code/offline_metrics.py" --snapshots "$out" --labels-dir "$labels" \
    --students-dir "$students" --parent-types "$parent_types" --device cuda --out "$out/checks/offline_metrics.json"
fi
if [[ -d "$out" ]]; then
  (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$out/SHA256SUMS"
  sha256sum "$out/SHA256SUMS" > "$tag-SHA256SUMS.sha256"
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-finished-utc.txt"
printf '%s\n' "$status" > "$tag-exit.txt"
exit "$status"
