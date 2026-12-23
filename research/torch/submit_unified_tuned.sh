#!/bin/bash
set -eo pipefail
source "/scratch/$USER/CV_project/torch/cluster.sh"
set -u
out="$PWD/runs/unified_tuning_20261220/logs"
mkdir -p "$out"
stage=$1
task=${2:-0}
dependency=${3:-}
cpus=2
mem=12G
limit=01:55:00
args=()
width=4
case "$stage" in
    check|select|partial|report) cpus=1; mem=8G; limit=00:12:00 ;;
    dev)
        if [[ "$task" == 2 || "$task" == 3 ]]; then width=1; fi
        args+=(--array="0-$((16/width-1))")
        ;;
    fit|replay) args+=(--array=0-2) ;;
    *) exit 2 ;;
esac
if [[ -n "$dependency" ]]; then
    args+=(--dependency="$dependency" --kill-on-invalid-dep=yes)
fi
sbatch --parsable --account="$BM_ACCOUNT" --partition=cpu_short --cpus-per-task="$cpus" --mem="$mem" \
    --time="$limit" --job-name="ut-$stage-$task" --output="$out/%A-%a.log" "${args[@]}" \
    torch/unified_tuned.sbatch "$stage" "$task" "$width"
