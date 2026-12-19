# PushT · Does exact DP outperform more supervised training?

## Decision

The primary contrast is **B3 minus B0_more under terminal feedback** in greedy final-query MSE averaged across +6 and +12. A negative difference favors exact DP. Evaluate v5b and v5c separately. Repeat with mixed feedback as a secondary comparison. The mixed objective uses the existing filename `dense`. A point estimate alone does not establish an improvement. Require the paired 95% interval to lie below zero for a cell-specific advantage, and report all four cells. If both trained arms lose against B0, a gain over more supervision means less degradation.

B4 minus B0_more tests annealed DP against continued supervision. Also report B0_more, B3 and B4 against unchanged B0. Retention, early risk and stochastic performance are diagnostics. No checkpoint selection or hyperparameter search.

## What is held fixed

Use the [original PushT study](../optimization_pusht_20261212/protocol.md) data, costs, frozen history-capable readers, causal features, width-256 scorer, four recent frames and two historical slots. Each objective, reader and actor has its own B0. All three active arms start from that exact saved B0 and a fresh AdamW optimizer with learning rate 0.001 and weight decay 0.0001. Reuse B3 and B4 epoch 30 weights from the original study. Score all four policies on CPU with the same evaluator and terminal greedy rule. Log deviations from the original GPU evaluation.

| Arm | Additional training |
| --- | --- |
| B0 | None |
| B0_more | Continue cross-entropy supervision on the final accumulated B0 records |
| B3 | Differentiate expected future prediction cost under the current policy at temperature one |
| B4 | Same DP training with temperature decreasing from one to 0.1 |

The supervised records came from the original behavior policies and two successive selector rollouts. At each sampled state, each drop is scored holding its two survivors fixed through the remaining queries. The labels are a softmax over negative costs standardized within that state. Reconstruct the records by replaying all three rounds of the archived procedure using the original thread count, seed and split. Require equal state counts, exact elementwise equality of all B0 weights, and the archived checkpoint and reader hashes before continuing. Record the regenerated state/label hash. Start from the **archived weights**, advance the shuffle generator past the 30 completed passes on the final set, and keep training with batches of 1,024 records. No new data collection or relabeling. Preserve the native update rules, including gradient clipping only in the DP arms. This tests two training recipes at fixed additional model compute. State coverage, update counts and targets differ, so it cannot identify any one of those mechanisms alone.

## Compute and uncertainty

Match the original [linear MAC accounting](../../scripts/train_scorer/optimization_pusht_compute.py). With feature dimension \(d\) and width \(h=256\), one supervised pool costs \(3(2dh+9h^2+3h)\) linear multiply–accumulates including backward. Compute each table's DP step cost on the full padded graph, multiply by 1,350 updates, then round to the nearest supervised pool. Truncate the last minibatch to hit that count. Log both totals, updates and elapsed time. Initial B0 training is shared. Replay is an audit cost, recorded separately from continuation. The cached reader tables are shared. The budget excludes evaluation, optimizer arithmetic, pointwise operations, and data movement. Elapsed time is hardware-dependent.

Use all 2,880 training episodes. Evaluate the original 96 development episodes from 32 disjoint physical families, each rendered with three siblings. Average siblings and the fixed reader × actor seed grid within family. Resample whole families together for 20,000 paired percentile draws with seed 20261212. The intervals condition on the seeds and describe individual contrasts, without a multiplicity correction. Reader 17 is an early view, readers 17 and 29 an interim view, and all three readers crossed with actors 17, 29 and 43 the full development result. No fresh confirmation data are accessed.

## Torch execution

Use the project's CPU partition, account and log settings. The array index is \(18o+6r+3v+a\), indexing objectives (terminal, dense), readers (17, 29, 43), variants (v5b, v5c) and actors (17, 29, 43) from zero. Index 34 uses the two-thread count of its original B0 receipt. The other tasks use six threads.

```bash
sbatch --array=0-35 torch/optimization_pusht_continue.sbatch fit
sbatch --array=0-35 torch/optimization_pusht_continue.sbatch score
sbatch torch/optimization_pusht_continue.sbatch report --stage cross --objective both
```

Fit already scores available DP checkpoints. The separate score action only needs to repeat cells awaiting those checkpoints. Run reporting after scoring the requested grid. Preserve the original archive. A replay mismatch stops that cell for investigation.

## Reconstruction exception and sensitivity analysis

The archived terminal v5c checkpoint for reader 29 and selector 17 could not be recovered by replay. The standard replay, a repeat on the original node and a separate replay through the original warm-start entry point all failed the exact tensor check. The cause is unresolved. Preserve the original archive. Do not pair a fresh continuation with the original B3 or B4. Report the complete reader-17 comparison and clean rendering separately. A complete-case summary must remove both arms for this missing pair and mark the omission.

For a separate sensitivity analysis, rebuild B0 once in a new directory with the original recipe. Record the final pool and target tensors and the new checkpoint hash. Refit continued CE, B3 and B4 from this single new checkpoint. Preserve every other pair. Report the rebuilt pair explicitly and keep the sensitivity results separate from the historical comparison. The mixed-feedback checkpoint for this pair passed the original equality check and requires no replacement.
