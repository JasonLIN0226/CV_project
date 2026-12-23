# Tuning one sampled retention policy

[Final paired results](results.md) · [FetchSlide diagnostic](fetch_diagnostic.md) · [Clean PushT CPU check](clean_cpu_check/results.md)

[Search protocol](protocol.md) · [Development results](tuning.md) · [Original results](../unified_retention_20261220/results.md)

All 15 refits passed verification. The selected configuration improved modified FetchSlide success from 42.95% to 45.26% (paired difference +2.31 percentage points, 95% interval +1.43 to +3.24). It kept one puck from each group in 97.53% of inventories, but the retained pair would have succeeded in only 43.60% of all inventories. None of the video tasks showed a clear change in the primary greedy metric. These results use previously studied splits. Intervals condition on the chosen configuration and three fitted seeds.

All 80 development fits passed. The single selected setting uses an interaction between each embedding and the pool mean. Its mean relative loss was 0.98630, with a close second at 0.98723 from halving the learning rate. These are selection scores. The same 16 paths, two slots, 128 hidden units, 30 epochs and AdamW learning rate 0.001 apply across tasks. The policy samples directly from its softmax.

The [trainer](../../scripts/train_scorer/unified_tuned.py) uses the original loss callbacks and sampled policy gradient. The uniform component is inside the policy used for both sampling and differentiation. Changes to the pooling input keep the parameter count fixed.

The [selection script](../../scripts/aggregate_results/select_unified.py) checks the full grid, writes tuning.md and freezes [one setting](selection.json) across tasks. The [report](../../scripts/aggregate_results/unified_tuned.py) verifies the refits and writes results.md and summary.json. It pairs the new policy with the original policy on each record.

The eight-setting search used 1,619,205,120 requests across all tasks, reduced to 369,983,926 evaluations by sharing duplicates within minibatches. Completed development fits used 24.81 hours summed over parallel jobs. A single PushT refit used 5.89–14.56 million forecasts after sharing. That is 9.7–24.1% of the 60.46 million required for a single exhaustive table. These ratios measure model calls per fit and exclude the search. A table can be reused across selector fits when the data, model and loss stay fixed.

| Cell | Development jobs | Three final fits |
|---|---:|---:|
| Cued turn | 27393029 and 27395489 | 27395582 |
| Occlusion | 27393031 and 27395507 | 27395584 |
| Clean PushT | 27393032 | 27395590 |
| PushT with distractors | 27393033 | 27395591 |
| Modified FetchSlide | 27393027 | 27395580 |

Five synthetic checks passed under job 27393004. Two slow workers risked hitting the wall-time limit. Jobs 27395489 and 27395507 restarted the unfinished configurations of cued-turn array index 3 and occlusion index 1 with the same settings and passive CPU thread waiting. Completed fits were preserved. Selection job 27395539 requires all 80 results and replaces the original dependency chain. Job 27395594 reports the refits. Jobs 27395642 and 27395643 evaluate and report the two cued-turn lengths using the same weights. We count training time for completed fits separately from queue time and aborted attempts.

## Reproduction

From the same scoped Torch root as the [original run](../unified_retention_20261220/README.md), with clean output folders, use the following Slurm submissions.

```bash
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
submit_tuning() { bash torch/submit_unified_tuned.sh "$@"; }
check=$(submit_tuning check)
jobs=""
for cell in 0 1 2 3 4; do
    job=$(submit_tuning dev "$cell" "afterok:$check")
    jobs="$jobs:$job"
    submit_tuning partial "$cell" "afterany:$job"
done
selection=$(submit_tuning select 0 "afterok$jobs")
refits=""
for cell in 0 1 2 3 4; do
    job=$(submit_tuning fit "$cell" "afterok:$selection")
    refits="$refits:$job"
    if [[ "$cell" == 0 ]]; then gate="$job"; fi
done
replay=$(submit_tuning replay 0 "afterok:$gate")
report=$(submit_tuning report 0 "afterok$refits:$replay")
```

The replay stage requires the verified cued-turn scenes from the default controls. The two supplementary checks used jobs 27402116 for the puck analysis and 27400410–27400411 for the CPU repeat. Submit them after the refits from the same shell.

```bash
source "/scratch/$USER/CV_project/torch/cluster.sh"
extra=(--parsable --account="$BM_ACCOUNT" --partition=cpu_short --cpus-per-task=2 --mem=12G)
sbatch "${extra[@]}" --dependency="afterok:$report" --time=00:15:00 torch/unified_tuned.sbatch diagnostic
cpu=$(sbatch "${extra[@]}" --dependency="afterok:$report" --time=01:55:00 torch/unified_tuned.sbatch device fit)
sbatch "${extra[@]}" --dependency="afterok:$cpu" --time=00:15:00 torch/unified_tuned.sbatch device compare
```
