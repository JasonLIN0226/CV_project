#!/bin/bash
# 事后探索性分析，未预登记
#
# Motion v2 post-hoc experiment 1 in ONE A100 allocation (the Burst A100 queue was ~13 h on 2026-12-09, so a
# second queue wait between 4.1 and 4.2 is avoided):
#   1. snapshots.py --device cuda          4.1: 18 set arms, snapshots at 0,25,...,300,500,1000, 17925 stack
#   2. check_reproduction.py --device cuda  CE vs 17925 histories, step-0 weights vs exported INIT .pt
#   3. offline_metrics.py --device cuda     hidden parent types only as analysis masks
#   4. gate_experiment1.py                 criteria fixed before any A100 result (see that file)
#   5. online_eval.py (only if the gate passed)   4.2 first batch: steps 0,100,50,150,300,1000 x 6 labels x
#                                          seeds 17/29/43 + one attention run, ordinary and long gap
#   6. SHA256SUMS of both output folders
# Wall clock: --time 0:55:00, so one submission that starts can never use more than 3300 A100 seconds; the
# online step gets the remaining time minus a 180 s margin through its own guard (expected need: ~300 s for
# steps 1-4 and ~1600 s for step 5, from 17925's per-run times).  A node that fails to boot (ResumeTimeout,
# seen twice on 2026-12-09) is billed ~567 s by sacct before Slurm requeues the job; those seconds are
# counted in the budget too.  The clone must stay at the same commit for
# the whole job (checked before every step).  If the job is stopped during step 5, continue it with
# RESUME=1 sbatch_gpu_online.sh (finished runs are kept).
# Stops: Slurm (proctrack/cgroup) sends scancel/time-limit SIGTERM only to this batch shell, so each step runs
# in the background and the shell forwards the signal to it and waits (online_eval.py then stops after the
# current episode and writes its status file); no further step is started and the bookkeeping still runs.
#SBATCH --job-name=mv2-posthoc-exp1
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:55:00
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-exp1-%j.stdout.log
#SBATCH --error=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-exp1-%j.stderr.log

set -euo pipefail
set -o noclobber
: "${SLURM_JOB_ID:?must run inside a Slurm allocation (sbatch), never on a login node}"
SECONDS=0
LIMIT=3300
export TZ=UTC PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

root=/scratch/xy3257/motion-v2-20261208-posthoc
repo="$root/repo"
logs="$root/logs"
snap="$root/${SNAP_OUT_NAME:-snapshots_gpu}"
online="$root/${OUT_NAME:-online_batch1}"
steps="${STEPS:-0,100,50,150,300,1000}"
py=/scratch/xy3257/motion-v2-20261031-deployment1/venv/bin/python
old=/scratch/xy3257/motion-v2-20261031-deployment3/repo
d2=/scratch/xy3257/motion-v2-20261101-step34-deployment2/repo
gpu17925="$d2/results/motion_v2/step3_4_recovery1/gpu"
code=experiments/motion_v2/posthoc_20261208
inventory="$repo/results/motion_v2/step3_4_recovery1/terminal_evidence/repo/results/motion_v2/step3_4_recovery1/gpu/artifact_sha256.json"
parent_types="$repo/results/motion_v2/posthoc_20261109/parent_types.json"
tag="$logs/job-$SLURM_JOB_ID"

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

[[ ! -e "$snap" ]] || { echo "refusing: $snap already exists (outputs are never overwritten)" >&2; exit 2; }
[[ ! -e "$online" ]] || { echo "refusing: $online already exists" >&2; exit 2; }
for path in "$gpu17925/labels/train" "$gpu17925/labels/validation" "$gpu17925/students" "$inventory" "$parent_types" "$py"; do
  [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 2; }
done
cd "$repo"
head0=$(git rev-parse HEAD)
printf '%s\n' "$head0" > "$tag-git-head.txt"
git status --porcelain --untracked-files=all > "$tag-git-status.txt"
[[ ! -s "$tag-git-status.txt" ]] || { echo "refusing: $repo is not a clean clone" >&2; exit 2; }
same_head() { [[ "$(git rev-parse HEAD)" == "$head0" ]] || { echo "the clone changed commit during the job" >&2; exit 2; }; }
sha256sum "$code"/*.py "$code"/*.sh experiments/motion_v2/step34_core.py experiments/motion_v2/step34_students.py > "$tag-code-sha256.txt"
"$py" -I -B -c 'import sys, numpy, torch; print(sys.version.split()[0], numpy.__version__, torch.__version__, torch.version.cuda, torch.cuda.is_available())' > "$tag-python.txt"
printf 'STEPS=%s SNAP=%s ONLINE=%s LIMIT=%s\n' "$steps" "$snap" "$online" "$LIMIT" > "$tag-options.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-started-utc.txt"

jobtmp="$root/jobtmp-$SLURM_JOB_ID"
mkdir "$jobtmp"
export TMPDIR="$jobtmp" TMP="$jobtmp" TEMP="$jobtmp" XDG_CACHE_HOME="$jobtmp/cache" TORCH_HOME="$jobtmp/torch"
export CUDA_CACHE_PATH="$jobtmp/cuda-cache" HF_HOME="$jobtmp/hf" MPLCONFIGDIR="$jobtmp/mpl" TRITON_CACHE_DIR="$jobtmp/triton"

status=0
child=
stop_signal=
on_stop() {  # forward Slurm's stop as SIGTERM to the running step; remembered so that no further step starts
  stop_signal=$1
  if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; fi
}
trap 'on_stop TERM' TERM
trap 'on_stop INT' INT
trap 'on_stop USR1' USR1
run_step() {  # run_step NAME COMMAND...; records the exit code and elapsed seconds
  local name=$1; shift
  same_head
  if [[ -n "$stop_signal" ]]; then  # stopped before this step: not started, job status 6
    printf 'stopped %s\n' "$stop_signal" > "$tag-$name.exit"
    if [[ $status -eq 0 ]]; then status=6; fi
    return 0
  fi
  local t0=$SECONDS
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
  printf '%s %s\n' "$rc" "$((SECONDS - t0))" > "$tag-$name.exit"
  if [[ $rc -ne 0 && $status -eq 0 ]]; then status=$rc; fi
  return 0
}
rc_of() { cut -d' ' -f1 "$tag-$1.exit" 2>/dev/null || echo missing; }

run_step snapshots "$py" -I -B "$code/snapshots.py" --labels-dir "$gpu17925/labels" --students-dir "$gpu17925/students" \
  --inventory "$inventory" --out "$snap" --device cuda
if [[ "$(rc_of snapshots)" == 0 && -f "$snap/run_summary.json" ]]; then
  mkdir "$snap/checks"
  run_step check_reproduction "$py" -I -B "$code/check_reproduction.py" --snapshots "$snap" --labels-dir "$gpu17925/labels" \
    --students-dir "$gpu17925/students" --device cuda --out "$snap/checks/check_reproduction.json"
  run_step offline_metrics "$py" -I -B "$code/offline_metrics.py" --snapshots "$snap" --labels-dir "$gpu17925/labels" \
    --students-dir "$gpu17925/students" --parent-types "$parent_types" --device cuda --out "$snap/checks/offline_metrics.json"
  if [[ -f "$snap/checks/check_reproduction.json" && -f "$snap/checks/offline_metrics.json" ]]; then
    status=0  # the gate below decides; a failed hard check makes the gate fail
    run_step gate "$py" -I -B "$code/gate_experiment1.py" --check "$snap/checks/check_reproduction.json" \
      --offline "$snap/checks/offline_metrics.json" --out "$snap/checks/gate.json"
  fi
fi
(cd "$snap" && find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$snap/SHA256SUMS" 2>/dev/null || true

if [[ "$(rc_of gate)" == 0 ]]; then
  deadline=$(( LIMIT - SECONDS - 180 ))
  printf '%s\n' "$deadline" > "$tag-online-deadline.txt"
  if (( deadline >= 600 )); then
    run_step online "$py" -I -B "$code/online_eval.py" \
      --assets "$old/results/motion_v2/v2_3_1/step2_gpu_attempt1" \
      --dataset "$old/results/motion_v2/v2_2/step1/data/dataset" \
      --longgap-dataset "$d2/results/motion_v2/step3_4/cpu/data/dataset" \
      --longgap-features "$gpu17925/longgap_features" \
      --students-dir "$gpu17925/students" --reference-17925 "$gpu17925" \
      --snapshots "$snap" --steps "$steps" --device cuda:0 --deadline-seconds "$deadline" --out "$online"
  else
    echo "not enough time left for the online step ($deadline s)" >&2; status=5
  fi
  if [[ -d "$online" ]]; then
    sums="$online/SHA256SUMS_job$SLURM_JOB_ID"
    (cd "$online" && find . -type f ! -name 'SHA256SUMS*' ! -name '*.partial' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$sums"
    sha256sum "$sums" > "$tag-online-SHA256SUMS.sha256"
  fi
else
  echo "gate did not pass (rc $(rc_of gate)); online evaluation not run" >&2
  [[ $status -ne 0 ]] || status=4
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-finished-utc.txt"
printf '%s %s\n' "$status" "$SECONDS" > "$tag-exit.txt"
exit "$status"
