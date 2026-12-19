#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source torch/cluster.sh
run="$BM_SCRATCH/reproduction/acquisition_motion_20261212"
if [[ -e "$run/reader.pt" || -e runs/acquisition_motion_20261212/summary.json ]]; then
    echo "Existing development results. Use a separate run directory for a new run." >&2
    exit 1
fi
mkdir -p "$run/logs"
submit() {
    local stage=$1
    shift
    sbatch --parsable --kill-on-invalid-dep=yes --account="$BM_ACCOUNT" \
        --job-name="am-$stage" --output="$run/logs/$stage-%j.log" "$@" \
        torch/acquisition_motion.sbatch "$stage" | cut -d';' -f1
}
test_id=$(submit test --partition=cpu_short --cpus-per-task=2 --mem=8G --time=00:15:00)
prep_id=$(submit prepare --partition=cpu_short --cpus-per-task=8 --mem=32G --time=00:40:00)
fit_id=$(submit train --dependency="afterok:$test_id:$prep_id" --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=00:45:00)
eval_id=$(submit score --dependency="afterok:$fit_id" --partition=cpu_short --cpus-per-task=4 --mem=16G --time=00:30:00)
printf 'checks %s\nprepare %s\nfit %s\nscore %s\n' "$test_id" "$prep_id" "$fit_id" "$eval_id"
