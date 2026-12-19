# Reproducing the target comparison

Start with a fresh copy of the [sparse PushT setup](../acquisition_sparse_20261214/reproduction.md). Keep its original results, training packages, observed targets, native CPU weights, H200 weights, changing-distractor projections and the study plans here. Fitting and aggregation use exclusive outputs. The new runs are the imitation controls. The observations, world model, supervised initialization if applicable, optimizer settings, logical visits and update order come from the previous runs. The new fits compare against the recorded receipts and verify the frozen weights at the end. The training script accesses only training data until the final weights are saved.

On the synced Torch project submit from the root through Slurm. This stage needs the project environment with PyTorch 2.5.1 and CUDA 12.1 on H200. The array index chooses one of seeds 17, 29, 43. Each task trains the supervised-start continuation followed by the random-start fit.

~~~sh
source torch/cluster.sh
sbatch --parsable -A "$BM_ACCOUNT" --constraint=h200 --gres=gpu:1 --array=0-2%3 torch/sparse_targets.sbatch
~~~

Use the matched local environment for the four-path CPU fallback, both sets of paired replays and the combined report. The archived CPU comparison used PyTorch 2.7.1. Run the last seven commands when the H200 outputs are present. The CLI validates source and model hashes, every native memory transition, replayed forecasts, held-action extensions and the squared-error decomposition. Torch array 26552884 completed all three tasks with exit code zero. The respective elapsed times were 3m27s, 3m32s and 3m29s. All six checkpoints were replayed after synchronization.

~~~sh
set -eu
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PY="$HOME/miniconda3/envs/pretrain/bin/python"
"$PY" -m unittest discover -s tests/pusht -p 'test_sparse_targets*.py'
for mode in warm4 cold4; do
    for seed in 17 29 43; do
        "$PY" scripts/train_scorer/sparse_targets_local.py "$seed" "$mode"
    done
done
"$PY" scripts/aggregate_results/sparse_targets.py warm4 cold4
"$PY" scripts/aggregate_results/sparse_targets_slots.py warm4 cold4
"$PY" scripts/aggregate_results/sparse_targets_content.py warm4 cold4
"$PY" scripts/aggregate_results/sparse_targets_report.py warm4 cold4
"$PY" scripts/aggregate_results/sparse_targets_content_report.py warm4 cold4
"$PY" scripts/aggregate_results/sparse_targets.py mixed16 cold16
"$PY" scripts/aggregate_results/sparse_targets_slots.py mixed16 cold16
"$PY" scripts/aggregate_results/sparse_targets_content.py mixed16 cold16
"$PY" scripts/aggregate_results/sparse_targets_report.py mixed16 cold16 warm4 cold4
"$PY" scripts/aggregate_results/sparse_targets_content_report.py mixed16 cold16 warm4 cold4
"$PY" scripts/aggregate_results/sparse_targets_interaction.py
"$PY" scripts/aggregate_results/sparse_targets_plot.py
~~~

The independent [replay](../../scripts/aggregate_results/sparse_targets.py) recomputes greedy pairs on CPU and compares decoded +6 and +12 features to directly measured futures. [Slot attribution](../../scripts/aggregate_results/sparse_targets_slots.py) reads the marker indices only after training for all retrospective interventions. The [training target](../../scripts/train_scorer/sparse_targets.py) uses only arrays of observations, commands and clock indices to compute the full-prefix forecast. Small test cases compare sampled gradients with a dense imitation table and change later observations to detect leakage.
