# Reproducing the sparse PushT study

Start at the project root. The original [A6 feature and checkpoint packages](../acquisition_pusht_20261212/protocol.md), [clock targets and supervision fits](../acquisition_crossover_20261212/protocol.md), [learned controls](../acquisition_learned_20261213/README.md), [random-start comparison](../acquisition_sampled_20261213/verified.md) and [matched supervised start](../acquisition_mixed_start_20261213/README.md) are prerequisites for replaying this study. These commands presume the archived input hashes and matching versions of the code. They are separate from the generic API, which only requires PyTorch and a policy and world model with the documented inputs.

## Core code

- [Sampler and greedy deployment](../../src/bounded_memory/methods/sampled_risk.py) handle equal-length streams and arbitrary positive slot counts. [Chunked backward](replay_method.md) bounds the differentiation graph by repeating the policy pass.
- [PushT implementation](../../scripts/train_scorer/acquisition_sparse.py) batches variable-length histories and uses the original two-slot scorer and model. All reported fits use the original single-pass estimator. [Training and greedy scoring](../../scripts/train_scorer/acquisition_sparse_run.py) log counts, timings, weights and every retained index. [Independent replay](../../scripts/aggregate_results/acquisition_sparse_check.py) recomputes observed feature errors.
- [Sparse supervised labels](labels.md) are a separate implementation check. The fitted supervised starts used the archived full preprocessing.

## Local checks and CPU runs

Use the matched local CPU environment with the archived A6 files under `build/acquisition_crossover_local_20261212`. The local analysis used PyTorch 2.7.1. The archive includes the terminal forecast inputs, normalized actions and projected observations, all-clock observed targets, bases, final and earlier full target snapshots and frozen world models. No exhaustive loss tensors are needed by the sampler.

~~~sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PY="$HOME/miniconda3/envs/pretrain/bin/python"
"$PY" -m unittest discover -s tests/pusht -p "test_sampled*.py"
"$PY" -m unittest discover -s tests/pusht -p "test_acquisition_sparse*.py"
"$PY" scripts/aggregate_results/acquisition_sparse_audit.py
"$PY" scripts/aggregate_results/acquisition_sparse_budget.py
~~~

Training commands apply to a fresh copy of the study directories with original inputs and plans in place. The fit entry points refuse existing output files. The second loop needs the verified mixed-supervised weights from the native staging job. The two CPU arms use the same samples of uniform random numbers. Actions can differ because the probabilities differ.

~~~sh
for i in 0 1 2 3 4 5; do
    "$PY" scripts/train_scorer/acquisition_sparse_local.py --task "$i"
done
for i in 0 1 2 3 4 5; do
    "$PY" scripts/train_scorer/acquisition_sparse_warm_cpu.py --task "$i"
done
~~~

## Slurm runs and archived controls

Use the cluster configuration in `torch/cluster.sh`. Submit from the synced project on Torch with the assigned project account. The study used PyTorch 2.5.1 with CUDA 12.1 and H200 for the primary comparison. One work item trains a single seed and rendering. Tasks 0–5 use the mixed supervised start with 16 paths, 6–11 a random start with 16 paths, and 12–17 the mixed start with four paths. Within a group the order is v5b then v5c for each world model seed 17, 29 and 43. Staging tasks hash and export only requested input receipts and checkpoints to the synced analysis cache.

~~~sh
source torch/cluster.sh
sbatch -A "$BM_ACCOUNT" torch/acquisition_sparse_stage.sbatch native
sbatch -A "$BM_ACCOUNT" torch/acquisition_sparse_baselines.sbatch
a=$(sbatch --parsable -A "$BM_ACCOUNT" --gres=gpu:1 --constraint=h200 --array=6-17%3 torch/acquisition_sparse.sbatch)
b=$(sbatch --parsable -A "$BM_ACCOUNT" --gres=gpu:1 --constraint=h200 --array=0-5%3 torch/acquisition_sparse.sbatch)
sbatch -A "$BM_ACCOUNT" --dependency=afterok:"$a":"$b" --kill-on-invalid-dep=yes torch/acquisition_sparse_stage.sbatch sparse
~~~

For the extension, run the local [hold simulator](hold_replay.md) followed by the [changing distractors](../../scripts/prepare_data/acquisition_sparse_changes.py). Each checks the development identities and reconstructed suffix. After the input maps and new image arrays sync, submit the two CPU encoding jobs to Torch. They use the archived I-JEPA checkpoint offline and check agreement with known original frames before encoding the new inputs.

~~~sh
sbatch -A "$BM_ACCOUNT" torch/acquisition_sparse_hold.sbatch
sbatch -A "$BM_ACCOUNT" torch/acquisition_sparse_changes.sbatch
~~~

## Analysis

Use the local environment above after the matching receipts and cache files arrive. The first block needs the six random-start CPU fits. The paired CPU analysis adds the other six fits. The final block needs the three H200 arms, the CPU fits and the archived controls. All primary metrics use matched family resampling. The [exposure analysis](exposure_plan.md) integrates probabilities after training using the small two-slot problem. No occupancy table is used by the sparse optimizer.

~~~sh
"$PY" scripts/aggregate_results/acquisition_sparse.py --arms cold4
"$PY" scripts/aggregate_results/acquisition_sparse_survival.py --arms cold4
"$PY" scripts/aggregate_results/acquisition_sparse_check.py --arms cold4
"$PY" scripts/aggregate_results/acquisition_sparse_exposure.py
"$PY" scripts/aggregate_results/acquisition_sparse_hold.py --cpu
"$PY" scripts/aggregate_results/acquisition_sparse_paired_cpu.py
"$PY" scripts/aggregate_results/acquisition_sparse_changes.py --stage paired

"$PY" scripts/aggregate_results/acquisition_sparse.py
"$PY" scripts/aggregate_results/acquisition_sparse_survival.py --arms mixed16 cold16 mixed4 cold4
"$PY" scripts/aggregate_results/acquisition_sparse_check.py
"$PY" scripts/aggregate_results/acquisition_sparse_hold.py
"$PY" scripts/aggregate_results/acquisition_sparse_changes.py
~~~

**Comparator correction.** A preliminary CPU summary used the archive's terminal-only `cold_DP` entry. The corrected mixed-objective comparison uses `cold_mixed_DP` from `targets`. The report generator verifies the named objective, starting weight identity, training targets, order and update count. Delay tables display the terminal-only control separately. This correction affected the reference column and contrasts. It changed no training run or prediction.

## Feedback and learned controls

The matched terminal-only CPU ablation requires the six completed random-start fits. It evaluates every visited memory before applying the terminal-only weights during optimization. The [interference experiment](changes_replay.md) and independent learned-control panel require the twelve model encodings from the changing-distractor batch. The paired stage needs both CPU starts. The full stage also needs all H200 weights. Run the baseline staging job before the hold analysis so the exact mixed comparator is available.

~~~sh
for i in 0 1 2 3 4 5; do
    "$PY" scripts/train_scorer/acquisition_sparse_terminal_cpu.py --task "$i"
done
"$PY" scripts/aggregate_results/acquisition_sparse_terminal.py
"$PY" scripts/aggregate_results/acquisition_sparse_baselines.py --stage paired
"$PY" scripts/aggregate_results/acquisition_sparse_baselines.py --stage all
~~~

## Execution record

Slurm 26540768 completed tasks 6 and 7 individually. With GPU allocations infrequent and each fit taking about two minutes, I grouped the 16 pending fits into three sequential batches in [the packed launcher](../../torch/acquisition_sparse_packed.sbatch). Slurm 26545965 runs the original training command in a fresh process per task and skips finished output paths. Job 26545967 stages the remaining weights on success. This changes how the jobs wait for hardware. It preserves individual training programs, input hashes, GPU type and optimizer schedules. Staging jobs 26542675 and 26544105 retrieved native inputs and the comparison checkpoints. The two encodings use Slurm 26543411 and 26544510. A held replacement batch that could not be released was cancelled while pending.

The packed command below replaces the two standard training submissions **only after** tasks 6 and 7 are complete. Use the earlier commands for a full fresh run.

~~~sh
packed=$(sbatch --parsable -A "$BM_ACCOUNT" --constraint=h200 --gres=gpu:1 --array=0-2%3 torch/acquisition_sparse_packed.sbatch)
sbatch -A "$BM_ACCOUNT" --dependency=afterok:"$packed" --kill-on-invalid-dep=yes torch/acquisition_sparse_stage.sbatch sparse
~~~

## Post-fit diagnostics

The slot intervention uses the corresponding learned-control table. For learning dynamics rerun the original CPU programs on the distractor training inputs only, collecting the post-deletion slot indices. The marker schedule comes from `acquisition_delay_20261213/v5c/diagnostic_train.pt`. The training replay checks fitted parameters and trajectories of the loss before reading it.

~~~sh
"$PY" scripts/aggregate_results/acquisition_sparse_slots.py --stage paired
"$PY" scripts/aggregate_results/acquisition_sparse_slots.py --stage all
for i in 0 1 2 3 4 5; do
    "$PY" scripts/aggregate_results/acquisition_sparse_learning.py --task "$i"
done
"$PY" scripts/aggregate_results/acquisition_sparse_learning.py
~~~

The two causal PaFu-KV variants use the archived heads and a change in permitted deletions. Score each panel after the associated baseline report exists. The post hoc exchange calculation uses the CPU diagnostic. The paired interference analysis uses all three H200 arms and the full learned panel.

~~~sh
"$PY" scripts/aggregate_results/acquisition_sparse_recency.py --stage paired
"$PY" scripts/aggregate_results/acquisition_sparse_recency_gap.py
"$PY" scripts/aggregate_results/acquisition_sparse_recency.py --stage all
"$PY" scripts/aggregate_results/acquisition_sparse_interactions.py
~~~

For interim inspection, Slurm 26548773 staged the 16-path checkpoints before the last group of four-path jobs finished. The standard sparse staging step verifies and exports the same files as part of the full set. Run the main and random-start H200 readouts separately to reproduce their stand-alone reports.

~~~sh
"$PY" scripts/aggregate_results/acquisition_sparse.py --arms mixed16
"$PY" scripts/aggregate_results/acquisition_sparse_check.py --arms mixed16
"$PY" scripts/aggregate_results/acquisition_sparse.py --arms cold16
~~~

The summary figure reads the completed training replay and the interaction table. It uses Matplotlib and requires no new inference.

~~~sh
MPLCONFIGDIR=build/acquisition_sparse_20261214/mpl "$PY" scripts/aggregate_results/acquisition_sparse_plot.py
~~~
