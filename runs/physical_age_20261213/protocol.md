# E4 · How late must the physical response estimate keep updating?

Specified before running new development fits. The [earlier E4 station screen](../roadmap_20261212/physical_e4_protocol.md) already established that an inexpensive running estimate is competitive. This diagnostic asks which historical updates are useful for choosing a physical push, given a **known stopping time** for each trajectory.

## Information access

For an archived trajectory of $T$ commands, number the observed poses from $0$ through $T$. All policies receive poses $T-3$ through $T$ and their four incoming commands at the decision. The eligible history ends at $H=T-4$. For each $d$ in $\{0,5,10,20,40,80\}$, initialize the historical register from pose zero, update it through the transition ending at $H-d$ inclusive, then freeze it. Thus exactly $d$ historical transitions are inaccessible to the response estimate. In the **first-pose-only** control, perform no transition updates. Stop on any prefix with $H\leq 80$ or inconsistent observation and command lengths. Report the actual stopping clocks.

The evaluator supplies the stop signal using the recorded sequence length. The writer sees only the two RGB-derived poses and intervening command in each permitted transition. Neither stop time nor the number of updates is a model input. Every register holds the original sixteen float16 fields, rounded after every transition, for 32 persistent bytes including the initial pose. For first-pose-only, three fields carry six bytes of information and the other thirteen stay zero. The feature width is identical. Keep no clock, keys, extra poses, hidden-state labels or other episode-specific state.

The first pose and recent poses still encode net displacement across the gap. The dropped transitions may include informative pushes, irrelevant motion or idle time. Physical timing, trajectory and feedback are unchanged. This is an information access diagnostic. It cannot isolate a causal effect of waiting longer or establish performance when the stopping time is unknown.

## Physical action and controls

Use the single-station factual table from [E4](../roadmap_20261212/e4_26431896.json). Keep the three unmarked exploratory pushes, 16 candidate actions of 32 commands each, arena constraints, five late rotation goals, ±4° tolerance, and open-loop continuation. Use all 128 training families and 32 development families in their original order, six siblings each. No new interactions, confirmation use, selector training or changes to E3 qualification.

Reproduce the archived recent-only, full-history, perfect factual choice and zero-gap results. Check zero-gap states, features, all actions and paired aggregate estimates. Require the one-thread zero-gap refit to reproduce archived choices before fitting the remaining arms. Stop on mismatch. For each access schedule fit a separate action-outcome model on the same 768 factual training rows. Use 192 ExtraTrees, all features, minimum leaf size two, one thread and seeds 17, 29 and 43. One outcome call at decision time predicts every action and goal, giving 640 bytes of transient float64 output. Choose the first maximizing action. Preserve choices, runtimes, access lengths and hashes.

## Comparison

Primary contrast is success at $d=80$ minus success at $d=0$. A negative upper 95% endpoint supports a loss from suppressing late updates under these conditions. A positive lower endpoint favors earlier freezing. Otherwise the contrast is inconclusive. Report the other gaps, first-pose-only, the $80$ versus first-pose-only contrast and action disagreement as exploratory. The latter contrast in success tests whether updating with the older transitions adds value to the initial and recent poses.

Average uniformly over the six siblings, five goals and three fitted seeds within each development family. Use 20,000 paired whole-family bootstrap draws with seed 12012 for 95% percentile intervals. Report individual seed and family means. These estimates condition on the fitted models and have no multiplicity correction. Separately fitted outcome models compare how well each information set can be used under this training recipe. They do not measure the value of one update to a fixed planner.
