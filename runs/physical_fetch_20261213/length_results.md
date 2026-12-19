# When many weak contacts beat two complete records

**Combining evidence about mass helped far more than saving two selected trials.** At 80 calibration shots the causal pair achieved 65.93% success. A 146-byte system-identification control reached 80.00%, or 14.07 points higher [11.67, 16.53]. Even choosing the true best launch on every case could only add 4.07 points [2.96, 5.23]. A ten-point advantage for another controller is impossible on this measured action table. This is a valuable negative control for the proposed selector.

[Simulation design](length.md) · [Primary estimator](length_model.md) · [Audit](length_audit.md) · [Likelihood control](likelihood.md) · [Full scores](length_model.json) · [Diagnosis](likelihood.json) · [Fresh replication plan](replicate.md)

## Physical setup

A Fetch arm measures each puck separately, then pushes one puck into the other. A request arriving after the last probe specifies how far to move the second puck. Forty different calibration speeds per puck, interleaved in random order, are all distinct from the 16 joint release amplitudes. The five prefix lengths give each model identical input order at its operating point. Increasing the length also increases the number of useful measurements and physical actions. It does not isolate the effect of waiting. Eighty probes are expensive and require repositioning, so this is a test of sample accumulation.

The study uses the original 96 training and 48 development collision fixtures. The 34,560 new calibration launches did not add independent evaluation fixtures. The [audit](length_audit.md) reproduced 144 additional shots exactly. No probe violated the center or height limits. A center could come within 0.74 mm of an edge. The first five probes missed one puck on a single development fixture. Every longer prefix covered both.

## What each controller knows

Each observation provides the puck and amplitude in one byte and 26 measured pairs of gripper and puck displacement in signed 0.1 mm units. An intact record costs 105 bytes. The physical decision model maps estimated friction, mass and the observed joint setup to success probabilities. The current geometry is visible only at decision time. The inverse and outcome models used true physical labels from the training fixtures. These are supervised identification diagnostics. Neither the calibrated instrument nor this model is a pretrained video world model.

- **Causal pair, 210 bytes.** Keep the two trials whose implied actions score best under a prediction using the three available trials. Every removal is permanent. While writing, use the training mean for unknown final geometry. Neither a learned selector nor an optimality claim is involved.
- **Full history and running mean, 34 bytes.** Average the predicted log friction and log mass separately for each puck. The same estimates and actions can be reproduced with four 64-bit sums and two one-byte counts. This equivalence is specific to the chosen full-history estimator.
- **Two speed ranges, 68 bytes.** Keep separate averages above and below a drive of 0.65, then map them to parameter estimates. The second estimator is trained on whole-reset out-of-fold predictions.
- **Accumulated likelihood, 146 bytes.** Keep the two friction sums, two counts and eight log scores per puck for candidate mass intervals. At each command, compare the eight early gripper displacements with empirical motion signatures at that amplitude. Add their log likelihoods and compute the mass from the normalized scores at query time. Shared training tables and model parameters are extra, separate from persistent episode state.

The last control was motivated by inspecting the earlier results. It approximates conditional independence across probes, even though they share a fixture and physical properties. Three training folds chose smoothing 0.1 and likelihood exponent 1. The earlier measurement resolution check motivated the choice of gripper ticks 3–10. Its body of evidence is exploratory. The fresh replication tests these fixed decisions.

## Matched development success

All entries are percentages except the last column, which reports percentage points. Each controller is scored on all five goals and nine profile pairs of every fixture. The fitted recent-only model achieved 52.13%, the true-parameter predictor 81.67%, and the best physically available action 84.07%. The outcome predictor is shared across the columns. The inverse and the stored observations differ.

| Probes | Full or 34 B | Two ranges | Causal pair | Best fixed pair rule | Likelihood | Maximum further gain [95%] |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 66.71 | 65.05 | 66.20 | 66.25 | 73.29 | 10.79 [8.43, 13.19] |
| 10 | 66.94 | 66.30 | 65.74 | 66.85 | 76.62 | 7.45 [5.79, 9.21] |
| 20 | 66.85 | 67.04 | 66.62 | 66.90 | 78.19 | 5.88 [4.21, 7.69] |
| 40 | 67.18 | 67.08 | 65.60 | 67.31 | 80.09 | 3.98 [2.78, 5.32] |
| 80 | 66.99 | 68.24 | 65.93 | 68.70 | 80.00 | 4.07 [2.96, 5.23] |

At 40 probes, full history exceeds recent by 15.05 points. The other mean-based full-history comparisons are below 15. The 34-byte state suffices to reproduce the full model, and a better compact estimate improves on it. The fixed rule column is the best observed rule at each length. Its winning rule keeps one shot per puck near a particular speed, with a fallback for an unobserved puck. Reported intervals use 20,000 paired resamples of 48 whole fixtures with all siblings, goals and policies grouped.

**Why the control improves.** Over 5 to 80 shots, the mean estimator's mass error barely changes, from 0.412 to 0.408 kg. Its per-shot estimates already mix evidence with the training prior. Averaging these estimates can remain conservative even after many measurements. Accumulating likelihoods instead lowered mass error from 0.257 to 0.137 kg. With 80 probes, substituting true masses now adds only 1.71 points and substituting true frictions changes success by −0.14 points. The data support an identification bottleneck. They do not isolate the exact role of every modeling choice or establish general sensor robustness.

Under this 16-action menu the headroom calculation compares a real compact baseline to a controller allowed to inspect every future outcome. It bounds even a learned selector with a different decoder. It does not bound a controller with a larger action set, additional attempts or different physical distribution. At five trials the bound alone is inconclusive. The observed causal policy nonetheless loses to the compact control at that length.

The [independent check](likelihood_checks.json) replayed all 86,400 decisions and compared the streamed state with the batch implementation. There was one small training inconsistency. For an unobserved puck at five probes, model selection used the mean of the candidate mass centers and deployment used the training geometric mean. Substituting the fold-specific geometric mean changed all fifteen training errors equally and left the chosen settings unchanged. Every fixture included both pucks from ten probes onward. The [joint audit](joint_checks.json) also checked the recorded selections across nested prefixes.

## Why the upper bound applies

For a fixed setup, physical profile and goal indexed by \(i\), let \(S_i(a)\) be success after physical execution of release \(a\). A policy can randomize over allowed commands, use an entirely different world model, or retain all the original frames. It still satisfies

\[
\sum_{a=1}^{16}\pi_i(a)S_i(a)-S_i(a_i^{\rm compact})
\leq \max_{1\leq a\leq16} S_i(a)-S_i(a_i^{\rm compact}).
\]

Averaging over all goals and profiles, then over matched setups, gives the reported ceiling minus compact success. The stronger the compact system, the smaller this upper bound. At 80 probes the correct count was 1,728 successes out of 2,160 setup–profile–goal cases against 1,816 possible successes. This leaves at most 88 extra successes. The ten-point rule would require 216. The numerical claim is exact for this measured deterministic action table. It is an estimate about a larger population.

From five to eighty probes, the [verified likelihood control](likelihood_checks.md) gained 6.71 points [4.68, 8.84]. From forty to eighty the change was −0.09 points [−0.79, 0.60]. These overlapping prefixes do not support a benefit from every additional probe.
