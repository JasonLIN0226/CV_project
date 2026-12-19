#!/usr/bin/env bash
# Invoke once from the synchronized checkout on Torch. Only submit Slurm jobs.
set -eo pipefail
cd "$(dirname "$0")/.."
source torch/cluster.sh
set -u
ready=${1:?Expected GPU render job and selector training job}
train=${2:?Expected selector training job}
scan=${3:-}
[[ "$ready" =~ ^[0-9]+$ && "$train" =~ ^[0-9]+$ ]] || exit 2
common=(--parsable --kill-on-invalid-dep=yes --account="${BM_ACCOUNT:?}")
gpu=(--comment="preemption=yes;preemption_partitions_only=yes;requeue=true"
    --gres=gpu:l40s:1 --cpus-per-task=4 --mem=48G --time=16:00:00 --array=0-4%5)
cpu=(--cpus-per-task=1 --mem=4G --time=00:15:00)
job=torch/native_rmbench.sbatch
grep -q 'RM_FIXED_SEEDS' scripts/evaluate/native_rmbench_resume.py
work="$BM_SCRATCH/reproduction/rmbench_m1_20261214"
test -s "$work/rm-receipts/$ready/ready"
unset RM_SERIES RM_FIFO_SERIES RM_PICKUP_REPLAY RM_STABILITY_JOB
export RM_FIXED_SEEDS=1 RM_READY_JOB="$ready" RM_TRAIN_JOB="$train"
if [[ -n "$scan" ]]; then
    [[ "$scan" =~ ^[0-9]+$ ]] || exit 2
    test -s "$work/stability-$scan/manifest.json"
    export RM_STABILITY_JOB="$scan"
else
    export RM_PICKUP_REPLAY=1
fi
fit=()
if [[ ! -s "$work/selector-$train/selector.pt" || ! -s "$BM_REPO/runs/original_benchmarks_20261214/train/$train/selector.sha256" ]]; then
    fit=(--dependency=afterok:"$train")
fi
fifo=$(sbatch "${common[@]}" "${gpu[@]}" --job-name=rm1-native \
    --export=ALL,RM_FIXED_SEEDS=1,RM_READY_JOB="$ready" "$job" fifo)
echo "native $fifo"
report="$fifo"
mode=paired-stable
if [[ -z "$scan" ]]; then
    report=$(sbatch "${common[@]}" "${cpu[@]}" --job-name=rm1-report --dependency=afterok:"$fifo" \
        --export=ALL,RM_SERIES="$fifo" "$job" aggregate)
    echo "native audit $report"
    mode=paired
fi
selector=$(sbatch "${common[@]}" "${gpu[@]}" --job-name=rm1-policy \
    "${fit[@]}" \
    --export=ALL,RM_FIXED_SEEDS=1,RM_READY_JOB="$ready",RM_TRAIN_JOB="$train" "$job" selector)
echo "selector $selector"
paired=$(sbatch "${common[@]}" "${cpu[@]}" --job-name=rm1-compare \
    --dependency=afterok:"$selector":"$report" \
    --export=ALL,RM_SERIES="$selector",RM_FIFO_SERIES="$fifo" "$job" "$mode")
echo "paired $paired"
