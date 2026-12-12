#!/bin/bash
# Submit from the synced checkout on Torch. Dependencies keep evaluation behind all fits.
set -euo pipefail
cd "$(dirname "$0")/.."
source torch/cluster.sh
run="$BM_SCRATCH/reproduction/motion_v2_per_step_20261210"
mkdir -p "$run/logs"
submit() {
    local stage=$1
    shift
    local id
    id=$(sbatch --parsable ${BM_ACCOUNT:+--account="$BM_ACCOUNT"} --partition=cpu_short \
        --job-name="mv2-clock-$stage" --output="$run/logs/${stage}_%A_%a.log" \
        "$@" torch/motion_v2_per_step.sbatch "$stage")
    echo "${id%%;*}"
}
tests=$(submit test --cpus-per-task=2 --mem=6G --time=00:20:00)
echo "tests $tests"
tables=$(submit tables --array=0-15%12 --cpus-per-task=2 --mem=4G --time=03:00:00)
echo "tables $tables"
train=$(submit train --dependency="afterok:$tests:$tables" --array=0-2 --cpus-per-task=8 --mem=20G --time=02:00:00)
echo "train $train"
evaluate=$(submit evaluate --dependency="afterok:$train" --cpus-per-task=8 --mem=16G --time=01:00:00)
echo "evaluate $evaluate"
