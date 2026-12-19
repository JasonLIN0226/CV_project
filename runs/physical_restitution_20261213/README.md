# PushT decision value with two contact restitution settings

**The 64-byte running summary reached 84.24% success. Even a perfect choice among these pushes could add only 2.43 points.** The primary experiment passed F1 and stopped at E3. Across the six hidden states, history was useful for identifying the mass distribution. Once center of gravity was given, knowing which of the two bounce settings applied had zero additional decision value on these cases.

[Locked design](protocol.md) · [Restoration and simulator parameters](development_fresh.json) · [Scored controls, uncertainty and ties](development_fresh.score.json)

| Measure | Oblique pushes, primary | Straight pushes, secondary |
|---|---:|---:|
| State information gain, percentage points | 26.58 | 38.94 |
| Extra gain from restitution given center of gravity, points | 0 | 0 |
| Recent observations | 60.90% | 50.49% |
| Recent with empty state | 60.31% | 48.99% |
| FIFO | 59.76% | 48.44% |
| Fixed observations | 69.65% | 61.35% |
| Random | 70.21% | 63.61% |
| Largest visual movement | 68.82% | 63.13% |
| Temporal coverage | 78.13% | 73.37% |
| Full-history features | 84.20% | 82.50% |
| Streaming response | 84.24% | 83.02% |
| Best factual action in hindsight | 86.67% | 85.63% |
| Full minus recent, points [95%] | +23.30 [19.90, 26.39] | +32.01 [27.05, 36.87] |
| Full minus streaming, points [95%] | −0.03 [−0.87, 0.80] | −0.52 [−1.35, 0.21] |
| Ceiling minus streaming, points [95%] | 2.43 [0.63, 4.65] | 2.60 [0.63, 5.10] |

## Which information changes the best action?

For each of 192 development queries, keep the recent images and commands fixed and vary center of gravity and restitution. At fixed center, the two restitution values share an optimal action for every one of the 2,880 geometry, center and goal combinations. In 2,492 oblique cases a push succeeds in both settings. In 386 neither setting admits a successful push. In the other two, one setting admits no successful push, so every action ties there. Ties are essential to the conclusion. Over 46,080 individual action–goal comparisons, 24 binary outcomes changed. The mean absolute change in final orientation was just 0.037°.

The simulator contact checks observed restitution 0 and 0.8, with zero contact friction and zero space damping coefficient in both cases. The original simulator setting strongly suppresses free motion. A separate full-history probe classified center of gravity with 95.49% accuracy and restitution with 48.96%. These results concern this push regime. The experiment cannot identify the separate causal effect of damping or generalize to other materials or action menus.

## Limits and verification

These systems learn action outcomes from RGB-derived geometric measurements and commanded waypoints. Their storage rules are fixed. The 64-byte estimate uses task-specific response statistics. The comparisons do not establish a pretrained visual model's performance. The open-loop bound applies only to these 16 actions under the measured execution rule. No new selector training or reserved evaluation followed this screen.

[Five tests and smoke run](job-26502630.log) preceded [collection](job-26502631.log) and [scoring](job-26502632.log) through the [CPU launcher](../../torch/physical_restitution.sbatch). All 128 training and 32 development families passed the joint prebranch checks. All three probes made contact in every sibling. The 768 factual training and 1,152 restored development scenarios comprised 61,440 action executions plus replay checks. Maximum repeated-branch discrepancy was zero. Confidence intervals resample whole development families 20,000 times and condition on three fitted seeds. The seed and menu comparisons are exploratory.
