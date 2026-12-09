#!/bin/bash
# 事后探索性分析，未预登记
#
# Motion v2 post-hoc plan section 4.1, CPU part, on Burst.  NOT submitted by the implementer.
# Runs, inside one CPU-only allocation (no GPU, no A100 seconds):
#   1. snapshots.py       CPU re-run of the 17925 student recipe (default 18 set arms), snapshots
#                         at steps 0,25,...,300,500,1000, no selection          -> $out
#   2. reference_fit.py   the ORIGINAL unmodified fit_students (54 arms) on the same CPU, as the
#                         same-platform bitwise reference for check (iv)        -> $out/reference_fit_cpu
#   3. check_reproduction.py                                                    -> $out/checks/check_reproduction.json
#   4. offline_metrics.py                                                       -> $out/checks/offline_metrics.json
#   5. SHA256SUMS of every file under $out                                      -> $out/SHA256SUMS
# 17925 trained on cuda:0 (torch 2.5.1+cu121); a CPU run matches it only at step 0, so all
# step>0 outputs are "cpu_rerun_of_17925_recipe" (review finding F2) and are never mixed with
# the 17925 checkpoints.  Hidden parent types are used only by offline_metrics.py, after all
# deletions are computed, as analysis masks.  No confirmation/test data are opened.
#
# Prerequisites, done by the user before sbatch (this script never clones, pushes or deletes):
#   - the branch holding experiments/motion_v2/posthoc_20261208/ is committed and pushed;
#   - a fresh clean clone of it at /scratch/xy3257/motion-v2-20261208-posthoc/repo;
#   - mkdir -p /scratch/xy3257/motion-v2-20261208-posthoc/logs  (Slurm does not create it);
#   - /scratch/xy3257/motion-v2-20261208-posthoc/snapshots_cpu does not exist yet.
# Submit from a login/OOD shell:
#   sbatch --parsable /scratch/xy3257/motion-v2-20261208-posthoc/repo/experiments/motion_v2/posthoc_20261208/sbatch_cpu.sh
# Optional: prefix INCLUDE_INDEPENDENT=1 to also run the 18 independent-architecture arms.
#SBATCH --job-name=motion-v2-posthoc-cpu
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-cpu-%j.stdout.log
#SBATCH --error=/scratch/xy3257/motion-v2-20261208-posthoc/logs/posthoc-cpu-%j.stderr.log

set -euo pipefail
set -o noclobber
: "${SLURM_JOB_ID:?must run inside a Slurm allocation (sbatch), never on a login node}"
export TZ=UTC PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=''

root=/scratch/xy3257/motion-v2-20261208-posthoc
repo="$root/repo"
logs="$root/logs"
out="$root/snapshots_cpu"
py=/scratch/xy3257/motion-v2-20261031-deployment1/venv/bin/python
gpu17925=/scratch/xy3257/motion-v2-20261101-step34-deployment2/repo/results/motion_v2/step3_4_recovery1/gpu
labels="$gpu17925/labels"
students="$gpu17925/students"
code=experiments/motion_v2/posthoc_20261208
# Repository copy of the 17925 export inventory (hashes verified at export time): every input must match it.
inventory="$repo/results/motion_v2/step3_4_recovery1/terminal_evidence/repo/results/motion_v2/step3_4_recovery1/gpu/artifact_sha256.json"
parent_types="$repo/results/motion_v2/posthoc_20261109/parent_types.json"
tag="$logs/job-$SLURM_JOB_ID"

# --- CPU-only allocation guard (pattern of experiments/gate_locked_test/evaluate.py:23) ---------------
scontrol_bin=$(command -v scontrol || echo /opt/slurm/bin/scontrol)
allocation=$("$scontrol_bin" show job -o "$SLURM_JOB_ID")
printf '%s\n' "$allocation" > "$tag-scontrol-start.txt"
field() { printf '%s\n' "$allocation" | tr ' ' '\n' | awk -v key="$1" 'index($0, key "=") == 1 && !seen {print substr($0, length(key) + 2); seen = 1}'; }
node=$(field NodeList)
[[ "$(field JobState)" == RUNNING ]] || { echo "guard: JobState is not RUNNING" >&2; exit 2; }
[[ "$(field Account)" == csci_ga_2271-2026fa ]] || { echo "guard: wrong account" >&2; exit 2; }
[[ "$(field Partition)" == n2c48m24 ]] || { echo "guard: wrong partition" >&2; exit 2; }
[[ "$node" == "$(hostname)" || "$node" == "$(hostname -s)" ]] || { echo "guard: NodeList $node is not this host" >&2; exit 2; }
[[ "$(field AllocTRES)" != *gres/gpu* ]] || { echo "guard: a GPU is allocated" >&2; exit 2; }

# --- input / clone checks --------------------------------------------------------------------------------
[[ ! -e "$out" ]] || { echo "refusing: $out already exists (outputs are never overwritten)" >&2; exit 2; }
for path in "$labels/train" "$labels/validation" "$students" "$inventory" "$parent_types" "$py"; do
  [[ -e "$path" ]] || { echo "missing: $path" >&2; exit 2; }
done
cd "$repo"
git rev-parse HEAD > "$tag-git-head.txt"
git status --porcelain --untracked-files=all > "$tag-git-status.txt"
[[ ! -s "$tag-git-status.txt" ]] || { echo "refusing: $repo is not a clean clone" >&2; exit 2; }
sha256sum "$code"/*.py "$code"/sbatch_cpu.sh experiments/motion_v2/step34_students.py > "$tag-code-sha256.txt"
"$py" -I -B -c 'import sys, numpy, torch; print(sys.version.split()[0], numpy.__version__, torch.__version__, torch.version.cuda)' > "$tag-python.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-started-utc.txt"

# Job-local temporary/cache folders (nothing is written into the clone).
jobtmp="$root/jobtmp-$SLURM_JOB_ID"
mkdir "$jobtmp"
export TMPDIR="$jobtmp" TMP="$jobtmp" TEMP="$jobtmp" XDG_CACHE_HOME="$jobtmp/cache" TORCH_HOME="$jobtmp/torch"

status=0
run_step() {  # run_step NAME COMMAND...; records the exit code, never aborts the remaining bookkeeping
  local name=$1; shift
  set +e
  ( set -o pipefail; "$@" 2>&1 | tee "$tag-$name.log" )
  local rc=$?
  set -e
  printf '%s\n' "$rc" > "$tag-$name.exit"
  if [[ $rc -ne 0 && $status -eq 0 ]]; then status=$rc; fi
  return 0
}

# Default: the 18 set arms.  Opt-in (sbatch --export=ALL,INCLUDE_INDEPENDENT=1 ...): also the 18 independent arms.
extra_arms=()
if [[ "${INCLUDE_INDEPENDENT:-0}" == 1 ]]; then extra_arms=(--include-independent); fi
printf '%s\n' "INCLUDE_INDEPENDENT=${INCLUDE_INDEPENDENT:-0}" > "$tag-options.txt"
run_step snapshots "$py" -I -B "$code/snapshots.py" --labels-dir "$labels" --students-dir "$students" \
  --inventory "$inventory" --out "$out" --device cpu ${extra_arms[@]+"${extra_arms[@]}"}
if [[ -f "$out/run_summary.json" ]]; then
  run_step reference_fit "$py" -I -B "$code/reference_fit.py" --labels-dir "$labels" --students-dir "$students" \
    --out "$out/reference_fit_cpu" --device cpu
  mkdir "$out/checks"
  if [[ -f "$out/reference_fit_cpu/summary.json" ]]; then
    run_step check_reproduction "$py" -I -B "$code/check_reproduction.py" --snapshots "$out" --labels-dir "$labels" \
      --students-dir "$students" --reference-fit "$out/reference_fit_cpu" --out "$out/checks/check_reproduction.json"
  else
    run_step check_reproduction "$py" -I -B "$code/check_reproduction.py" --snapshots "$out" --labels-dir "$labels" \
      --students-dir "$students" --out "$out/checks/check_reproduction.json"
  fi
  run_step offline_metrics "$py" -I -B "$code/offline_metrics.py" --snapshots "$out" --labels-dir "$labels" \
    --students-dir "$students" --parent-types "$parent_types" --out "$out/checks/offline_metrics.json"
fi

if [[ -d "$out" ]]; then
  (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$out/SHA256SUMS"
  sha256sum "$out/SHA256SUMS" > "$tag-SHA256SUMS.sha256"
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$tag-finished-utc.txt"
printf '%s\n' "$status" > "$tag-exit.txt"
exit "$status"
