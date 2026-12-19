# The benefit of observed-future feedback depends on the start and the query

**Expanded results.** The [17-control comparison](../acquisition_mixed_start_20261213/README.md) now includes 16-path policy gradients from all three starts. None of the matched mixed-MSE differences established a benefit of exact DP. The original panel below is preserved.

**On clean PushT, the final-supervised start followed by mixed observed-future DP beat all 14 trained control configurations on mixed forecast MSE. On distractors, the primary test, it beat three.** The other eleven differences were inconclusive. The 14 rows include variants of the same methods. They do not represent 14 independent publications. All results use the frozen A6 world model on 32 reused development families.

[Locked protocol](protocol.md) · [Original scores](results.md) · [Exploratory interactions](start_interaction.md) · [Verification](../../scripts/aggregate_results/check_pusht_panels_20261213.py)

## Does changing the target help?

In each comparison both selectors start with identical parameters, train with exact DP on all decisions and use two historical frames plus four recent frames. The only change within a row is whether the target is the observed future or the full-prefix forecast. Negative differences favor observed futures. The greedy metric gives half its weight to earlier queries, half to the final query. Each query averages +6 and +12 standardized feature MSE.

| Mixed MSE, observed minus imitation | Clean [95%] | Distractors [95%] |
|---|---:|---:|
| Random start | +0.03561 [0.02150, 0.04918] | **+0.00323 [−0.00270, +0.00939]** |
| Final-supervised start | −0.01378 [−0.02301, −0.00454] | +0.00117 [−0.00821, +0.00948] |
| Mixed-supervised start | −0.01815 [−0.02541, −0.01108] | −0.00112 [−0.00806, +0.00525] |

The bold comparison was primary. For all three starts on distractors the intervals include zero. Both supervised starts previously used labels derived from observed outcomes. Only the cold comparison isolates the target throughout training.

## What changed on clean PushT?

After seeing the results we [decomposed the reversal](start_interaction.md). Providing final supervision before fitting reduced mixed MSE by 0.04891 for observed targets. Imitation changed by +0.00047 [−0.00566, +0.00679]. The paired difference of changes was −0.04939 [−0.06168, −0.03673], with the same sign across all three seed pairs. Supervised initialization includes extra training. This does not separate additional compute from prior supervision.

The clean advantage depends on **which forecasts matter**. From a cold start the observed-target selector gained 0.03876 on earlier queries but lost 0.10997 on the final one. After the final-supervised start it gained 0.06385 earlier and lost 0.03630 at the end. The final deficit shrank enough that the earlier advantage carried the equally weighted average. Imitation still made better final forecasts. For these fixed policies the gap at final-query weight w is approximately

    (1 − w) × (−0.06385) + w × 0.03630.

The sign switches near w = 0.638. This is a descriptive reweighting of existing forecasts. It cannot choose a training objective for a robot without specifying how and when the robot acts.

**What accounts for the smaller final deficit?** A [local CPU replay of 3,456 saved pair selections](terminal_decomposition.md) separated distance to the full forecast from movement in the direction of its prediction error. With random initialization the observed-target forecast paid 0.14625 more squared distance from the full forecast than imitation. Its alignment with corrections to the full forecast recovered 0.03628, leaving a 0.10997 loss. After the final-supervised start these contributions were +0.04387 and −0.00757. The deficit shrank primarily because the selected forecast stayed closer to the full one. This is a decomposition of the realized errors. It does not identify the cause of the optimization behavior.

## Which comparisons support a stronger claim?

On clean histories the reference beat every listed control in mean mixed error in each of the three seed pairs. Its closest pooled competitor was imitation from mixed supervision with final feedback, a difference of −0.01161 [−0.02063, −0.00250]. Continued mixed supervision from the same start trailed by 0.01460 [0.00643, 0.02294].

With distractors the reference beat its unchanged supervised start and the two project PaFu-KV adaptations. The 17, 29 and 43 world-model seeds respectively had lower mean error than 13, 12 and 1 of the 14 configurations. The pooled contrast to continued mixed supervision was −0.00679 [−0.01440, +0.00099]. The PaFu-KV adaptations have different inputs and training costs. The matched full-prefix target uses output imitation only. The [sampled-gradient comparison](../acquisition_sampled_20261213/protocol.md) has its own protocol.

## Checks and limits

Six H200 jobs in array 26494572 and report 26494706 completed. The six CPU PaFu-KV fits and archived crossover controls all enter the panel. Local verification reproduced the paired scores, decisions and shared B6 controls. The [interaction analysis](../../scripts/aggregate_results/acquisition_start_interaction.py) verified every target comparison against the original summary before computing differences of differences.

The paired 95% intervals use 20,000 common resamples of whole families, conditional on three matched fits. Intervals are unadjusted across exploratory comparisons. Other observed-target DP variants are outside the 14 control rows. Clean history was a secondary setting. No new families, robot actions or simulator outcomes were evaluated. The [Mac replication](../acquisition_learned_mac_20261213/README.md) uses overlapping families and is reported separately.
