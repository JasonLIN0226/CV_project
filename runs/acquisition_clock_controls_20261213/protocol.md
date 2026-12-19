# Does retaining a pair beat using the four recent frames alone?

This development analysis extends [A2–A3](../../docs/context-retention-for-pretrained-world-models.md#a3-evaluation) to the [mixed objective](../acquisition_learned_20261213/protocol.md). It follows inspection of learned-policy results and [two-query controls](../acquisition_transfer_20261212/results.md). It is exploratory. Existing scores, decisions and weights remain frozen.

## Matched query rule

For each episode with final query Q, let L(t) be the mean standardized feature MSE of the forecasts at t+6 and t+12 given the logged action sequence. Earlier error is the arithmetic mean over all eligible decision clocks t from 6 through Q−1. Mixed error is half earlier error plus half L(Q). Average episodes equally. A long episode has the same aggregate weight as a short one. Use the 96 validation episodes from 32 related groups for each rendering. Keep the three existing world-model and selector pairs (17, 113), (29, 127), (43, 149). No training, test-set access, cue labels or extra simulator trials.

## Systems

Replay recent-only A0 and the adapter trained with all history masked (A-empty). With the common frozen full-prefix adapter A6, replay empty slots, the newest eligible pair, the first two frames, the first and most recent eligible frames, online maximum visual distance, and the exact expected loss of a two-item uniform reservoir. A reservoir has uniform pair marginals at each clock. Averaging the losses over those pairs gives its expected additive score without drawing paths. Also include all eligible frames as a larger-budget reference. Compare all nine controls to saved H200 greedy scores for both final-supervised and mixed-supervised starts followed by mixed exact DP or mixed 16-path policy gradient. Compare the matched full-prefix imitation continuations as well. Keep these controls separate from the trained panel. Only comparisons within the same frozen adapter isolate retention.

## Inference and checks

Focus on the prespecified learned-panel reference (final supervision then mixed exact DP) versus A0 and A-empty for mixed error. Report earlier and final effects separately against both no-history systems. Show both renderings, all retained controls and both initializations. Report 95% paired percentile intervals, 20,000 common resamples of 32 whole families with seed 65433, retaining all siblings and fits in each group. Negative selector minus control favors the selector. Intervals condition on fitted models, with no multiplicity correction. Check frozen inputs, family identities and query counts. Match archived controls at the final and 20-steps-earlier queries within 0.00005. Use the local CPU for the common scoring pass and keep these families separate from prospective evidence. These comparisons measure forecasting under recorded actions. They give no estimate of closed-loop success.
