#!/bin/bash
set -eo pipefail
source "/scratch/$USER/CV_project/torch/cluster.sh"
set -u
out="$PWD/runs/unified_retention_20261220"
mkdir -p "$out/logs"
name=$1
slot=$2
array=${3:-0-2}
depend=${4:-}
args=(--parsable --account="$BM_ACCOUNT" --job-name="ur-$name" --array="$array" --output="$out/logs/%A-%a.log")
if [[ -n "$depend" ]]; then args+=(--dependency="afterok:$depend" --kill-on-invalid-dep=yes); fi
extra=()
case "$slot" in
    encode) args+=(--partition=cpu_short --cpus-per-task=16 --mem=38G --time=03:00:00) ;;
    video) args+=(--partition=cpu_short --cpus-per-task=4 --mem=12G --time=01:55:00); extra+=(--device cpu) ;;
    cpu|test) args+=(--partition=cpu_short --cpus-per-task=2 --mem=16G --time=01:45:00); extra+=(--device cpu) ;;
    smoke) args+=(--partition=cpu_short --cpus-per-task=2 --mem=18G --time=00:16:00); extra+=(--device cpu --smoke) ;;
    gpu) args+=(--gres=gpu:1 '--constraint=h200|h100|l40s|a100' '--comment=preemption=yes;requeue=true' --cpus-per-task=4 --mem=28G --time=00:55:00) ;;
    *) exit 2 ;;
esac
sbatch "${args[@]}" torch/unified_retention.sbatch "$name" "${extra[@]}"
