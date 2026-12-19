# Motion development evidence for the manuscript

**TL;DR** The current Motion result supports learned selection within a shared reader on a visual forecast metric. Improving over the original recent model or recovering the task-relevant hidden motion remains unresolved.

## Supportable claims with development scope

1. **Selection and content both matter within a fixed adapter.** On the 96 reused Motion families, greedy A4 lowered raw I-JEPA MSE versus each tested budget-two rule under the same residual reader. The difference versus FIFO was −0.000239 [−0.000317, −0.000165]. Replacing retained content while keeping its age raised error by 0.000336 [0.000252, 0.000427]. The primary metric measures forecasts in the original feature units. [A results](README.md)
2. **Selection gain and acquisition gain can differ.** A4 versus the untouched A0 gave +0.000208 [−0.000302, +0.000707] in visual error and +0.000982 [+0.000325, +0.001670] in decoded position error. Visual improvement over a masked reader concentrates in the pair mean. The latter is a post hoc decomposition of squared error, with no mechanistic attribution to a specific distractor. [Decomposition](posthoc_decomposition.json)
3. **Matching the current selector's histories is insufficient in this schedule.** C1 trained with a diverse mixture of fixed policies outperformed C2 on the same held-fixed A4 contexts and under native selectors for every reader and selector seed combination. C2 met the 1% terminal tolerance but failed to reduce the early penalty. C2 uses a snapshot of the current greedy selector each round while the actor minimizes expected risk under its stochastic policy. Physical trajectories are fixed throughout. [C results](C.md)
4. **Extra trainable components did not fix the acquisition gap.** This implementation of cross-attention increased visual error. Unfreezing the temporal MLP in addition to updating the selector and residual adapter increased both visual and position error relative to the matched adapter-plus-selector control. The image encoder and projections remained fixed. [A5 and A7](extensions.md)

## Gaps that block stronger claims

| Proposed claim | Missing evidence |
|---|---|
| The model acquired useful long-term memory over its original pretrained predictor | A reliable gain versus A0 and A-empty on an endpoint reflecting ambiguity resolution, plus low-history preservation on adequately many independent families. Only 11 families support the current low-history proxy and none has a legal older pair from the same segment. |
| The selector learned to retain the information needed to recover motion | The retained inputs differ between siblings in only 31.5% of families averaged over seeds. Both informative frames survive in 6.25% of episodes. Forcing the annotated pair also fails to improve position. Distinguish retention, representation and the reader's learned mapping in a new development study. |
| Memory improves physical decisions | No physical action intervention, planner comparison or success metric was evaluated in Motion. Require action-ranking and task-success evidence under matched physical conditions. |
| This method transfers to independently pretrained world models | Motion A0 was pretrained in-house. A separate public model must pass native forecasting checks, then the matched A0, A-empty, random, FIFO and learned comparisons. |
| Effects generalize beyond development | Freeze one comparison, eligibility criteria, minimally meaningful effect, scoring rule and failure conditions before collecting untouched families. Current 95% intervals resample the 96 development families conditional on nine crossed seed combinations and are exploratory. |
| The exact method is scalable or globally optimal | Dynamic programming exactly averages the stochastic policy's feasible decisions for two retained observations on each recorded trajectory. It supplies neither a global optimum guarantee nor a demonstration for larger budgets. |

No fresh confirmation or registered validation data entered these runs. No success claim is based on the historical position decoder, which is an evaluation-only diagnostic.
