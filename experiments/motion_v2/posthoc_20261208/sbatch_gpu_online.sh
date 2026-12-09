#!/bin/bash
# 事后探索性分析，未预登记
#
# Motion v2 post-hoc plan 4.2 (experiment 1): online irreversible B=2 evaluation of the A100 student
# snapshots (sbatch_gpu_snapshots.sh output) on the 96 ordinary and 96 long-gap validation pairs, plus one
# attention run per interval as the sanity check (17925: ordinary 100 %, h3 position MSE 0.00914680).
# Default = first batch: steps 0,100,50,150,300,1000 x 6 labels x seeds 17/29/43.  Step 0 is the same
# initial weights for every label of a seed, so those runs are evaluated once per seed and copied.
# Environment overrides: STEPS (comma list), OUT_NAME (output folder name), RESUME=1 (continue a stopped
# run of the same configuration; finished runs are kept, never overwritten).
# Wall clock: --time 1 h and an in-process guard at 3300 s, so one submission can never use more than
# 3600 A100 seconds.
# Stops: Slurm (proctrack/cgroup) sends scancel/time-limit SIGTERM only to this batch shell and SIGKILLs the
# rest of the step once the shell exits, so Python runs in the background and the shell forwards the signal
# and waits: online_eval.py stops after the current episode and writes status_attempt_N.json, and the
# bookkeeping below still runs.  After a hard stop (SIGKILL, node loss) RESUME=1 sets aside what the killed
# attempt left half-written and continues (online_eval.py docstring).
#SBATCH --job-name=mv2-posthoc-online
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-online-%j.stdout.log
#SBATCH --error=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-online-%j.stderr.log

set -euo pipefail
set -o noclobber
: "${SLURM_JOB_ID:?must run inside a Slurm allocation (sbatch), never on a login node}"
export TZ=UTC PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

root=/scratch/xy3257/motion-v2-20261208-posthoc
repo="$root/repo"
logs="$root/logs"
out="$root/${OUT_NAME:-online_batch1}"
snapshots="$root/${SNAP_OUT_NAME:-snapshots_gpu}"
steps="${STEPS:-0,100,50,150,300,1000}"
py=/scratch/xy3257/motion-v2-20261031-deployment1/venv/bin/python
old=/scratch/xy3257/motion-v2-20261031-deployment3/repo
d2=/scratch/xy3257/motion-v2-20261101-step34-deployment2/repo
code=experiments/motion_v2/posthoc_20261208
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

resume=()
if [[ "${RESUME:-0}" == 1 ]]; then
  [[ -d "$out" ]] || { echo "RESUME=1 but $out does not exist" >&2; exit 2; }
  resume=(--resume)
else
  [[ ! -e "$out" ]] || { echo "refusing: $out already exists (pass RESUME=1 to continue it)" >&2; exit 2; }
fi
[[ -f "$snapshots/checks/check_reproduction.json" ]] || { echo "missing reproduction check of $snapshots" >&2; exit 2; }
cd "$repo"
git rev-parse HEAD > "$tag-git-head.txt"
git status --porcelain --untracked-files=all > "$tag-git-status.txt"
[[ ! -s "$tag-git-status.txt" ]] || { echo "refusing: $repo is not a clean clone" >&2; exit 2; }
sha256sum "$code"/*.py "$code"/*.sh experiments/motion_v2/step34_core.py experiments/motion_v2/step34_students.py > "$tag-code-sha256.txt"
printf 'STEPS=%s OUT_NAME=%s RESUME=%s SNAP=%s\n' "$steps" "$out" "${RESUME:-0}" "$snapshots" > "$tag-options.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-started-utc.txt"

jobtmp="$root/jobtmp-$SLURM_JOB_ID"
mkdir "$jobtmp"
export TMPDIR="$jobtmp" TMP="$jobtmp" TEMP="$jobtmp" XDG_CACHE_HOME="$jobtmp/cache" TORCH_HOME="$jobtmp/torch"
export CUDA_CACHE_PATH="$jobtmp/cuda-cache" HF_HOME="$jobtmp/hf" MPLCONFIGDIR="$jobtmp/mpl" TRITON_CACHE_DIR="$jobtmp/triton"

child=
stop_signal=
on_stop() {  # forward Slurm's stop as SIGTERM to the running Python process; after it ended this only records it
  stop_signal=$1
  if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; fi
}
trap 'on_stop TERM' TERM
trap 'on_stop INT' INT
trap 'on_stop USR1' USR1
set +e
"$py" -I -B "$code/online_eval.py" \
  --assets "$old/results/motion_v2/v2_3_1/step2_gpu_attempt1" \
  --dataset "$old/results/motion_v2/v2_2/step1/data/dataset" \
  --longgap-dataset "$d2/results/motion_v2/step3_4/cpu/data/dataset" \
  --longgap-features "$d2/results/motion_v2/step3_4_recovery1/gpu/longgap_features" \
  --students-dir "$d2/results/motion_v2/step3_4_recovery1/gpu/students" \
  --reference-17925 "$d2/results/motion_v2/step3_4_recovery1/gpu" \
  --snapshots "$snapshots" --steps "$steps" --device cuda:0 --deadline-seconds 3300 \
  --out "$out" ${resume[@]+"${resume[@]}"} &
child=$!
if [[ -n "$stop_signal" ]]; then kill -TERM "$child" 2>/dev/null; fi
wait "$child"
rc=$?
while kill -0 "$child" 2>/dev/null; do  # wait returned early because a trapped signal arrived
  wait "$child"
  rc=$?
done
child=
set -e
[[ -z "$stop_signal" ]] || printf '%s\n' "$stop_signal" > "$tag-stop-signal.txt"
printf '%s\n' "$rc" > "$tag-online-exit.txt"
if [[ -d "$out" ]]; then
  sums="$out/SHA256SUMS_job$SLURM_JOB_ID"
  (cd "$out" && find . -type f ! -name 'SHA256SUMS*' ! -name '*.partial' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$sums"
  sha256sum "$sums" > "$tag-SHA256SUMS.sha256"
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-finished-utc.txt"
exit "$rc"
