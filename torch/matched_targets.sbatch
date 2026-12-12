#!/bin/bash
# Submit from the synced checkout. Each array element runs on a Slurm compute node.
set -eo pipefail
source torch/cluster.sh
source "$BM_CONDA_SH"
conda activate "$BM_CONDA_ENV"
set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1
if [[ ! -d "$BM_MOTION_ROOT/motion-v2-20261031-deployment3" ]]; then
    export BM_MOTION_ROOT="$BM_SCRATCH/motion_v2_baselines_20261204/frozen"
fi
run="$BM_SCRATCH/reproduction/matched_targets_20261210"
out="$BM_REPO/runs/matched_targets_20261210"
mkdir -p "$run" "$out"
seeds=(17 29 43)
case "$1" in
    tables) python scripts/prepare_data/motion_v2_imitation.py --out "$run" --shard "$SLURM_ARRAY_TASK_ID" ;;
    motion|pafu) python scripts/train_scorer/motion_v2_matched_targets.py "$1" --seed "${seeds[$SLURM_ARRAY_TASK_ID]}" --run "$run" --out "$out" ;;
    report-motion) python scripts/aggregate_results/matched_targets.py motion --out "$out" --run "$run" ;;
    report-pusht)
        panel="$BM_REPO/runs/pusht_baselines_20261204"
        python scripts/aggregate_results/matched_targets.py pusht --out "$out" --run "$run" --publish-pusht-to "$panel"
        python scripts/aggregate_results/pusht_baselines.py --run "$panel" --study-report "$BM_REPO/runs/pusht_cog_20261124/README.md" ;;
    pusht|replay-pusht) versions=(v5c v5b)
        corpora=(pusht-cog-v5c-marker-r4-d2-t960-20261123 pusht-cog-v5b-marker-r4-t960-20261120)
        v=$((SLURM_ARRAY_TASK_ID / 3))
        seed=${seeds[$((SLURM_ARRAY_TASK_ID % 3))]}
        data="$BM_SCRATCH/pusht/${corpora[$v]}"
        dest="$out/pusht/${versions[$v]}/seed_$seed"
        mkdir -p "$dest"
        export PYTHONPATH="$BM_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
        if [[ $1 == replay-pusht ]]; then
            python scripts/evaluate/pusht_baselines.py --version "${versions[$v]}" --seed "$seed" --methods controls \
                --data-root "$BM_SCRATCH/pusht" --out "$out/pusht" --threads "$SLURM_CPUS_PER_TASK"
            exit
        fi
        python -m bounded_memory.environments.pusht.retention_pusht_cog --data "$data" --features "$data-ijepa" \
            --predictors "$data-ijepa/predictors" --seeds "$seed" --threads "$SLURM_CPUS_PER_TASK" \
            --supervision full_history --output "$dest/training.json" --episode-results "$dest/episodes.json" \
            --checkpoint-dir "$run/pusht/${versions[$v]}/seed_$seed" ;;
    *) echo "unknown stage: $1" >&2; exit 2 ;;
esac
