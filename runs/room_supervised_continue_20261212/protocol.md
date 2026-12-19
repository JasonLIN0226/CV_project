# Does switching to exact policy optimization help at fixed compute?

This is an exploratory extension of [the frozen-reader comparison](../room_learned_comparison_20261212/protocol.md). It uses the same five development rooms. Its primary endpoint is paired greedy restoration success for final-query training, reported separately for cabinets and switches. Mixed feedback is a secondary analysis. Earlier inspections of B0 and exact DP used these same rooms.

Use the archived RGB reader and B0 for each task, feedback schedule and seed (17, 29, 43). Reconstruct the last B0 training set by replaying the original three rounds in kitchens 1–16. Check recovered weights against B0. This replay only reconstructs data and audits provenance. Always initialize from the archived checkpoint. Neither continuation calls the predictor again after constructing the common forecast table.

| Arm | Update after B0 | Steps | Pools per step | Gradient clipping |
|---|---|---:|---:|---:|
| B0 | None | 0 | — | — |
| Exact DP | Differentiate expected forecast loss through all nine drops | 360 | 64 histories × 165 pools | 1 |
| Matched CE | Continue cross-entropy on B0's last pool dataset and soft labels | 360 | 10,560 | 1 |
| Original-batch CE | Same shuffled examples as matched CE | 3,713 | 1,024 with a final 512 | None |

All three updates use a fresh AdamW optimizer, learning rate 0.001 and weight decay 0.0001. Continue the original permutation stream after 12 supervised epochs. The two CE arms see the same 3,801,600 pools in the same order with different minibatch boundaries. For every arm instrument the linear layers to count forward, weight-gradient and applicable input-gradient multiply–accumulates. Timing excludes data recovery, evaluation and initialization. Optimizer, activation and recurrence costs are outside the MAC count.

Select the last epoch or last budgeted update without development tuning. Greedily score all 720 requests per task and seed against the same measured transitions from kitchens 21–25. Pair within room and seed, average seeds, then enumerate all 3,125 ordered bootstrap resamples of five rooms. Give unadjusted 95% percentile intervals. Report the primary exact DP minus matched CE difference, the same comparison with original-batch CE and each change from B0. Brier errors and goal-view retention are secondary. Interpret this as a joint change to the distribution of training states, supervision and continuation policy. The training data are offline and the physical actions are replayed.

## Execution record

Torch array 26422019 produced five fits. The switch seed 17 worker stalled during reconstruction of the second supervised dataset. Job 26422460 reran that seed with both datasets recovered before changing the training thread count. All 12 original B0 parameter sets reproduced exactly. Job 26422461 checked the paired results. Greedy DP success agreed with the earlier run for every request.

The [post-hoc deployment check](stochastic.md) in job 26422592 used the same checkpoints and applied the original stochastic deletion rule at temperature 1. This diagnostic followed the observation that sampled and greedy results diverged on PushT. The prespecified primary comparison remains greedy success.
