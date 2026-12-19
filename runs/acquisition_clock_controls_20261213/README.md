# The benefit of two old frames depends on when forecasts count

**With distractors, most of the gain at the last query disappears once earlier forecasts count.** Relative to the original four-frame world model, using two selected frames reduced average final error by 14.6% on distractors and increased average earlier error by 9.5%. The equally weighted mixed score improved by 0.7% with an interval covering zero. On clean PushT the mixed improvement was 5.7%.

[Design](protocol.md) · [Matched comparisons and intervals](results.md) · [All family contrasts](summary.json) · [Weighting calculation](weights.json) · [Separate learned comparison](../acquisition_mixed_start_20261213/README.md)

We kept the original reference selector, trained with final supervision and then mixed exact DP. It uses the frozen A6 adapter, two older slots and the same four recent frames available to the unaugmented model. There are 96 episodes in each rendering with three matched model fits. We score logged +6 and +12 standardized feature predictions. Negative differences favor the selector.

| MSE difference from recent only [paired 95%] | Clean | With distractors |
|---|---:|---:|
| Mean before the final query | +0.05417 [+0.03632, +0.07253] | +0.07223 [+0.06051, +0.08592] |
| Final query | −0.13238 [−0.16799, −0.09702] | −0.08177 [−0.10498, −0.05756] |
| Half earlier, half final | −0.03911 [−0.05970, −0.01930] | −0.00477 [−0.01702, +0.00810] |
| Equal weight per query within episode | +0.05024 [+0.03272, +0.06816] | +0.06899 [+0.05752, +0.08225] |

![Fixed-policy error as a function of final-query weight](weights.png)

The last row and figure are post hoc sensitivity checks. With fixed forecasts, the difference is (1 − w) times the mean earlier difference plus w times the final difference. The mean changes sign at about 29% final weight for clean and 47% with distractors. A uniform average assigns the final query only one share out of roughly 48. We used each episode's own query count. These crossings describe the existing forecasts. Retraining with different weights or changing the actions could change the curves.

## Why the comparison matters

- **Selection within A6.** On mixed error, the reference outperformed each of the five fixed two-frame rules on both renderings. On clean PushT, maximum visual distance produced better final forecasts than the selector. The selector's advantage over that rule came from earlier forecasts.
- **Benefit of adding the memory system.** On distractors the reference improved on the trained empty adapter by 0.01297 [0.00053, 0.02487] in mixed MSE. Against the original world model the interval included zero. Which frames to keep and whether to use a history adapter are distinct questions.
- **Where the earlier loss appears.** With distractors the earlier penalty of 0.07223 breaks down into 0.01449 from adding an empty-trained adapter, 0.03450 from changing to A6 with masked slots, and 0.02324 from filling those slots. On clean PushT the selected-minus-masked earlier gap was inconclusive. Masked slots may be unusual for A6. This accounting does not attribute the entire penalty to frame selection.
- **Decision relevance.** The right weight depends on the forecasts a controller uses and how errors change actions. A last-query advantage is useful for a single late request. These data give no direct measure of physical success.

## Reproduction

The [local CPU replay](../../scripts/evaluate/acquisition_clock_controls.py) verifies the source, model, development tensors and paired clocks before scoring. It checks the terminal and twenty-steps-earlier results against [archived scores](../acquisition_transfer_20261212/results.md). Each of six runs used 4,572 eligible queries and 1,963,545 legal pairs. The reservoir averages their losses at each query, giving its exact expected additive error. The [paired analysis](../../scripts/aggregate_results/acquisition_clock_controls.py) verifies the H200 results separately. The [sensitivity analysis](../../scripts/aggregate_results/acquisition_clock_weights.py) uses direct family resampling. The [audit](../../scripts/aggregate_results/check_acquisition_clock_controls.py) replays the final pairs chosen by sampled estimators and recomputes the intervals. [Verification](verification.json) reproduced 430 intervals and 1,728 terminal forecasts. The largest terminal MSE discrepancy was below 0.00000071.

The unit of inference is the development family. We used 20,000 common bootstrap draws with seed 65433, holding three siblings and all fitted seeds together inside each of 32 groups. Intervals are pointwise and unadjusted for multiple comparisons. Both hardware implementations use these same families. No confirmation families entered this study.
