# Independent check of the 146-byte FetchSlide control

**Verified.** With 80 calibration shots the likelihood control succeeded on 1,728 of 2,160 paired decisions. At most 1,816 could succeed under this launch menu, even knowing each trajectory's outcome. That leaves **4.07 percentage points** [2.96, 5.23] for any method above this control on these development cases. From ten shots onward even the upper endpoint of the paired interval is below the ten-point target.

| Probes | Likelihood | Causal pair | Likelihood minus pair, pp | Menu ceiling minus likelihood, pp [95%] |
|---:|---:|---:|---:|---:|
| 5 | 73.29% | 66.20% | +7.08 | 10.79 [8.43, 13.19] |
| 10 | 76.62% | 65.74% | +10.88 | 7.45 [5.79, 9.21] |
| 20 | 78.19% | 66.62% | +11.57 | 5.88 [4.21, 7.69] |
| 40 | 80.09% | 65.60% | +14.49 | 3.98 [2.78, 5.32] |
| 80 | 80.00% | 65.93% | +14.07 | 4.07 [2.96, 5.23] |

Likelihood success rose by 6.71 points [4.68, 8.84] from five probes to 80. The final doubling from 40 to 80 changed it by −0.09 [−0.79, 0.60]. Those changes use the same paired family draws as the prefix results. More trials also mean more calibration interactions. These comparisons do not isolate the effect of elapsed time.

## What was verified

- Reconstructed all 103,680 ordered calibration addresses and their crossed puck profiles, including both amplitude schedules and the 80-way permutation at each reset. Verified the gripper coordinate, ticks 3–10 and 0.1 mm rounding. Of 11,520 development shots, 107 signatures were unseen at their commanded amplitude and 69 required averaging tied nearest matches.
- Built an independent categorical count table and repeated the full three-fold tuning grid on the 96 training resets. Refitted the friction inverse and outcome forest before opening development data or the saved scores. Replayed all 86,400 method-goal decisions across five prefixes, including the causal retention trace. Every action matched. The 80 saved family statistics and intervals matched within 7 × 10⁻¹⁶.
- Verified a record-by-record state with 16 float64 log likelihoods, two float64 log-friction sums and two uint8 counts. This occupies exactly 146 persistent bytes, below the 210-byte cap. Neither a copy of the historical records nor a separate episode clock is needed. The current input, shared lookup tables, forests, transient batch computations and observed final fixture are separate from this state. The script's batched arrays consume more than 146 bytes per stream.
- Four synthetic tests checked ties and unseen signatures, profile ordering, the state layout and missing-puck fallback, and independence from future arrivals.

## Minor discrepancy and scope

For a puck with no observations, training-fold scoring assigned the uniform mean of the eight mass centers, 1.963 kg. Deployment instead used the training geometric mean, 1.851 kg. The five-probe prefix missed a puck on six training resets and one development reset. All longer prefixes covered both pucks. Using the respective fold-training geometric mean shifted all 15 tuning losses by the same −0.000159 kg. It left smoothing 0.1 and likelihood power 1.0 unchanged. This discrepancy does not change the reported actions.

This compact control uses training physics labels, known mass support and a conditional-independence approximation. The deployment inputs are observed commands and displacements plus the visible final fixture. The experiment measures a modified two-puck task with repeated resets. The 2,160 decisions share just 48 development families. Intervals use 20,000 whole-family draws with seed 191223 and hold fits fixed. The ceiling applies to the specified 16 launches. It does not bound success under another control menu.

[Original protocol](likelihood.md) · [Original scores](likelihood.json) · [Check script](../../scripts/aggregate_results/physical_fetch_likelihood_checks.py) · [Check receipt](likelihood_checks.json) · [Tests](../../tests/pusht/test_physical_fetch_likelihood.py)
