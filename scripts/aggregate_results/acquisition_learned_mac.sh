#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin="$HOME/miniconda3/envs/pretrain/bin/python"
out=runs/acquisition_learned_mac_20261213
for variant in v5c v5b; do
    seeds=()
    for seed in 29 43 17; do
        seeds+=("$seed")
        prefix="${variant}_${#seeds[@]}"
        if [[ -s "$out/results_$prefix.md" && -s "$out/summary_$prefix.json" ]]; then
            continue
        fi
        until [[ -s "$out/$variant/targets_$seed.json" ]]; do
            if ! tmux -L cvwm1212 has-session -t "${1:?worker session required}" 2>/dev/null; then
                if [[ ! -s "$out/$variant/targets_$seed.json" ]]; then
                    echo "Training worker ended before $variant $seed"
                    exit 1
                fi
            fi
            sleep 30
        done
        date
        "$python_bin" scripts/aggregate_results/acquisition_learned_mac.py --version "$variant" --seeds "${seeds[@]}"
    done
done
