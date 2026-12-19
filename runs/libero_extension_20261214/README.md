# A heavier plate exposes a calibration problem in LIBERO

**The load changes which push works, but the tested memory selector has no clear advantage.** In the precision task, knowing the exact physical state could improve success by 20.83 percentage points. The fitted model gained only 6.77 points from all 120 historical observations. Two measurements at fixed times scored 41.15%, compared with 40.63% for an adaptive causal reference. This misses both the 15-point history requirement and the 10-point retention margin in [E3](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification).

**The largest observed change came from recalibration.** On the same heavy-plate test cases, a model fitted to the original light plate scored 9.38% using three endpoint displacements. The same procedure fitted on equally many heavy-plate trials reached 31.25%, an improvement of 21.88 points [12.50, 32.29]. That change concerns the mapping from past interactions to actions. A separate experiment is needed to attribute improvements to a learned selector.

![Success of the 16 motions under matched physical changes and heavy-plate transfer](results.png)

[Design](protocol.md) · [Controls](analysis.md) · [Transfer plan](transfer_protocol.md) · [Action choices and paired results](summary.json) · [Transfer and identification](transfer.json) · [Reproduction](reproduction.md)

## What changed in the simulator?

We used the [LIBERO-Goal Panda plate task and action menu](../physical_libero_20261213/README.md). In MuJoCo, the original plate weighs 11.52 g. The new version weighs 115.22 g with tenfold principal inertias, the same geometry and no visual marker. Each load is crossed with two coefficients of sliding friction, 0.60 and 0.95. A design trial suggested that 1.35 frequently stopped the heavier plate short, so this study excludes that earlier condition. Results below apply to this modified task. Comparisons to the previous three-friction averages would conflate physical changes.

Training used 12 resets, each supplying four physical conditions. Development used another 16 resets. Each candidate starts from the same recorded MuJoCo integration state within a reset. The arm attempts 16 pushes covering four lateral extents at four press profiles. Each stops at the first native success or its motion limit. The precision question also requires the plate center to land within 9 mm of 180, 210 or 240 mm along the lateral axis. This target is disclosed after memory writing. Scoring all three requests reuses each physical execution.

The policy observes gripper positions at millimeter resolution, the preceding command rounded to thousandths and a common probe clock. Three separate calibration trials supply 40 readings each. The setup is restored between trials and at decision time. The same four recent observations are provided in all conditions. This is a controlled repeatable fixture using proprioception. Continuous long-delay generalization and vision remain outside its scope.

## F1 · Does hidden physics change the decision?

| Diagnostic | Native goal | Precision goal |
|---|---:|---:|
| Best shared action for each reset and goal | 90.63% | 41.67% |
| Best action with additional load knowledge | 90.63% | 44.79% |
| Best action with additional friction knowledge | 90.63% | 55.21% |
| Best action for each individual physical state | 90.63% | 62.50% |
| Reset and goal pairs lacking any shared optimum | 0.00% | 66.67% |
| Requests with no successful candidate | 9.38% | 37.50% |

These bounds grant reset identity and evaluate actions from their executed returns. The measured state gain is zero on the native criterion and **20.83 points [16.67, 25.52]** on precision. Relative to the shared optimum, knowing just friction contributes 13.54 points [10.42, 16.15] and knowing just load contributes 3.13 [0.52, 6.25]. With friction already available, revealing load contributes another 7.29 [3.65, 11.46]. These are conditional optima on the action table. A fitted decision rule can score below the shared optimum because it must generalize across resets.

## Does the observable history help?

Every fitted controller predicts action success using the five nearest training trajectories, including ties at the fifth distance. The selector receives no simulator state, contact labels or observation of future outcomes. The bounded methods may retain 42 bytes in addition to the public clock, current input and shared recent context.

| Method | Stored history | Native success | Precision success |
|---|---:|---:|---:|
| Recent only | 0 B | 89.06% | 30.21% |
| All calibration observations | 2,400 B | 87.50% | 36.98% |
| Ten streaming principal components | 40 B | 87.50% | 38.02% |
| Three endpoint displacements | 18 B | 89.06% | 39.58% |
| Two fixed stroke endpoints | 42 B | 87.50% | 41.15% |
| FIFO | 42 B | 87.50% | 40.63% |
| First and last readings | 42 B | 87.50% | 40.10% |
| Two scheduled press readings | 42 B | 81.25% | 29.17% |
| Uniform reservoir, exact pair average | 42 B | 86.33% | 37.02% |
| Adaptive causal reference | 42 B | 87.50% | 40.63% |
| Same reference given the goal early | 42 B | 87.50% | 41.15% |
| Privileged true parameters with a training-average action table | Diagnostic | 87.50% | 36.98% |
| Privileged best singleton for each request | Diagnostic | 89.06% | 58.33% |
| Privileged best zero, one or two readings per request | Diagnostic | 89.06% | 58.85% |

- The precision gain of full history over recent is +6.77 points [0.00, 14.06]. Native success changes by −1.56 [−4.69, 0.00]. A separate classifier with **labeled training conditions** identifies the joint load and friction in 78.13% of development cases from history, versus 25% from recent. The physical state is partially observable, while the fitted action estimator still struggles. Even a training lookup with the true parameters misses many feasible successes. This implicates action prediction across resets as an additional limitation.
- The streaming projection uses a fixed time-indexed matrix fitted only on training traces. Ten components capture 99.42% of training variance and preserve 190 of 192 full-history precision actions. A full 48-template distance accumulator gives exact full-history choices in 384 bytes, beyond the 42-byte limit.
- The causal reference scores the actions resulting from each allowable deletion against a five-neighbor estimate based on the visible triple. It shares its two final records across the three possible requests. This greedy procedure has no optimality guarantee. Its precision advantage over the fixed endpoints is −0.52 points [−4.69, 3.65].
- An outcome-aware choice among all 7,140 pairs, 120 singletons and the empty memory can reach 58.85%. This leaves room in principle for another selection method under this action decoder. The benefit of that upper bound over the best single observation is only 0.52 points [0.00, 1.56]. Little of the observed ceiling depends on combining two observations.

The fixed and FIFO controls make one final lookup. The adaptive reference uses four conceptual lookups at each of 118 overflows and one final lookup. The PCA control accumulates 10 projected values on each tick before one final lookup. The history gate already fails. We stopped before further recurrent controls, trained selectors, F2, F3 or confirmation. This is a task screen, with no claim about pretrained model performance.

## Does the learned response transfer to heavier objects?

| Same number of training examples in each row | Recent | Full history | Endpoint memory | Projection |
|---|---:|---:|---:|---:|
| Light fit, light test | 35.42% | 48.96% | 52.08% | 48.96% |
| Light fit, heavy test | 25.00% | 20.83% | 9.38% | 20.83% |
| Heavy fit, heavy test | 25.00% | 27.08% | 31.25% | 28.13% |

All three fits use 24 training cases. The pooled analysis above uses 48. With the same heavy test cases in the last two rows, recalibration improves the full-history estimate by 6.25 points [−2.08, 14.58], with an inconclusive interval. Endpoint memory changes considerably more. Retaining a response that worked on the original object can lead to systematically wrong choices when the load shifts.

## Verification and scope

The two workers ran 896 new action branches plus 56 repeats, 168 calibration trials and 105,445 commands in total, excluding startup and design. The earlier experiment provided 896 standard-load choices. Across the two loads all 336 calibration strokes registered physical contact. No development continuation violated the recorded workspace bounds. The new collection took about 17 minutes elapsed on two local CPU workers. Scoring took 3.1 seconds.

The [independent replay](replay.json) regenerated the four recent measurements under each physical setting and matched all 112 records. All eight independently replayed action branches were identical, including four nominal-density control updates. The [numerical check](verification.json) verified 2,816 chosen actions and 45,312 irreversible writes, with six additional [unit tests](../../tests/pusht/test_libero_extension.py).

Intervals resample the 16 development resets 20,000 times, grouping physical alternatives, goals and methods. They condition on training families, use no multiplicity adjustment, and describe exploration on reused development fixtures. No held-out benchmark data were accessed.
