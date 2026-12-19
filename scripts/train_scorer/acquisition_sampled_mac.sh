#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTORCH_ENABLE_MPS_FALLBACK=0
python_bin="$HOME/miniconda3/envs/pretrain/bin/python"
out=runs/acquisition_sampled_mac_20261213
cluster=runs/acquisition_sampled_20261213
exact=runs/acquisition_learned_mac_20261213
selection="$out/local_start.txt"
if [[ -s "$out/results.md" && -s "$out/summary.json" ]]; then exit 0; fi
cluster_ready() {
    if [[ ! -s "$selection" && -s "$cluster/results.md" && -s "$cluster/summary.json" ]] &&
       "$python_bin" -B scripts/aggregate_results/check_acquisition_sampled.py; then
        echo "Full H200 study verified before Mac sampled fitting began. Skipping replication."
        date
        exit 0
    fi
}
date
echo "Checking GPU parity at the next available slot"
"$python_bin" -B scripts/train_scorer/acquisition_sampled_mac.py --check-only
echo "GPU check passed"
until [[ -s "$exact/results_v5b_3.md" && -s "$exact/results_v5c_3.md" ]]; do
    cluster_ready
    if ! tmux -L cvwm1212 has-session -t '=target-report' 2>/dev/null && [[ ! -s "$exact/results_v5b_3.md" ]]; then
        echo 'Exact comparison did not complete'
        exit 1
    fi
    sleep 45
done
cluster_ready
if [[ ! -s "$selection" ]]; then date > "$selection"; fi
for seed in 29 43 17; do
    if [[ ! -s "$out/v5c/sampled_$seed.json" ]]; then
        date
        "$python_bin" -B scripts/train_scorer/acquisition_sampled_mac.py --seed "$seed"
    fi
done
date
"$python_bin" -B scripts/aggregate_results/acquisition_sampled_mac.py
date
