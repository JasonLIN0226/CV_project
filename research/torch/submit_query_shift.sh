#!/bin/bash
# Run from the synced repository root on Torch. Only submit work and inspect receipts here.
set -eo pipefail
source torch/cluster.sh
set -u
out="$BM_REPO/runs/pusht_query_shift_20261220"
mkdir -p "$out/logs"
function submit_clock_array() {
    local stage=$1 condition=$2 slot=$3 array=$4 dependency=$5
    shift 5
    local args=(--parsable --account="$BM_ACCOUNT" --array="$array" --job-name="qs-${condition:0:3}-$stage-${1:-}" --output="$out/logs/%A-%a.log")
    if [[ -n "$dependency" ]]; then args+=(--dependency="$dependency" --kill-on-invalid-dep=yes); fi
    if [[ "${QS_PREEMPT:-0}" = 1 && "$slot" != cpu && "$slot" != pca ]]; then
        args+=(--comment="preemption=yes;preemption_partitions_only=yes;requeue=true")
    fi
    case "$slot" in
        cpu) args+=(--partition=cpu_short --cpus-per-task=4 --mem=16G --time=00:55:00) ;;
        recurrent) args+=(--partition=cpu_short --cpus-per-task=4 --mem=12G --time=05:50:00) ;;
        baseline) args+=(--partition=cpu_short --cpus-per-task=4 --mem=12G --time=02:00:00) ;;
        pca) args+=(--partition=cpu_short --cpus-per-task=8 --mem=40G --time=00:55:00) ;;
        paired) args+=(--gres=gpu:1 '--constraint=h200|h100|l40s|a100' '--comment=preemption=yes;requeue=true' --cpus-per-task=4 --mem=28G --time=01:30:00) ;;
        gpu) args+=(--gres=gpu:h200:1 --cpus-per-task=4 --mem=28G --time=00:40:00) ;;
        fit) args+=(--gres=gpu:h200:1 --cpus-per-task=4 --mem=28G --time=00:12:00) ;;
        extra) args+=(--gres=gpu:l40s:1 --cpus-per-task=4 --mem=32G --time=01:40:00) ;;
        *) exit 2 ;;
    esac
    sbatch "${args[@]}" torch/query_shift.sbatch "$stage" "$condition" "$@"
}
case "$1" in
  init)
    for name in scripts/train_scorer/query_shift_{common,world,selectors}.py scripts/prepare_data/query_shift_projection.py torch/query_shift.sbatch; do test -s "$name"; done
    handle=$(submit_clock_array world final cpu 0-5 '')
    echo final "$handle"
    handle=$(submit_clock_array world balanced fit 0-5 '')
    echo balanced "$handle"
    handle=$(submit_clock_array projection allpca pca 0-1 '')
    echo projection "$handle"
    ;;
  one) shift; submit_clock_array "$@" ;;
  *) exit 2 ;;
esac
