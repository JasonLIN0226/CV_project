# Exact versus sampled credit on PushT

**Expanded results.** The [17-control comparison](../acquisition_mixed_start_20261213/README.md) now includes 16-path policy gradients from all three starts. None of the matched mixed-MSE differences established a benefit of exact DP. The original panel below is preserved.

**No same-start comparison identified a clear advantage for exact DP.** The two training procedures integrate or sample the same later costs, respectively. Exact integration removes path sampling noise. That property alone gives no guarantee of a better greedy policy after training.

[Design](protocol.md) · [Forecast scores by seed](results.md) · [Extended comparison](extended.md) · [Independent Mac check](../acquisition_sampled_mac_20261213/verified.md)

| Greedy mixed MSE, exact minus sampled | Clean [95%] | Distractors [95%] |
|---|---:|---:|
| Random start | +0.00672 [−0.00305, +0.01600] | **+0.00119 [−0.00287, +0.00591]** |
| Final-supervised start | −0.00224 [−0.01040, +0.00558] | +0.00053 [−0.00415, +0.00512] |

Negative differences favor exact DP. The bold comparison was primary. Both implementations used the same observation and action inputs, two older frames and four recent observations, 1,350 updates and last checkpoints. Both evaluated all candidate logits. The sampled estimator used 16 paths per history under the current policy. Earlier and final components are reported separately. On the Mac the same cold-start distractor contrast was +0.00283 [−0.00253, +0.00833]. This is an implementation check using the same families.

## What changes when the panel includes sampled gradients?

On clean PushT the reference policy, final supervision followed by mixed exact DP, beat 15 of 16 configurations on mixed MSE. The unresolved comparison was sampled credit from the identical supervised start. The reference retained three clear advantages on distractors. In this expanded analysis no exact configuration beat every control on distractors.

A different policy, mixed supervision followed by mixed exact DP, beat all 16 listed configurations on the clean rendering. Relative to sampled credit **from final supervision**, the gap was −0.00814 [−0.01689, −0.00041]. This result motivated the [missing same-start control](../acquisition_mixed_start_20261213/protocol.md). It combines a different supervised checkpoint with the change of gradient estimator. The expanded ranking is exploratory, with multiple uses of the same 32 development families. A configuration is a training recipe, so 16 configurations represent fewer than 16 distinct methods.

## Checks

All six tasks in H200 array 26510042 and CPU report 26510182 completed. An [independent recomputation](../../scripts/aggregate_results/check_acquisition_sampled.py) verified all 16 matched metric intervals, training counts, parameter and checkpoint identities, source hashes, pairing, and every deployment score used in the aggregates. The direct and factorized greedy scorers agreed on the terminal pair in every recorded case. The [extended analysis](../../scripts/aggregate_results/acquisition_extended_panel.py) recovered the previous 14 controls before adding the two sampled arms.

For all comparisons, the paired bootstrap resampled three-sibling families with all fits together 20,000 times. Intervals condition on the fitted models and have no adjustment for exploring alternatives. Policy optimization used standardized observed-future error after +6 and +12 steps. This comparison did not test a sparse implementation, new physical trajectories, or robot task success.
