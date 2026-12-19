# The strongest clean result survives imitation controls but has no clear edge over sampling

**Matching the starting checkpoint removed the apparent sweep.** With clean PushT histories, mixed supervision followed by exact DP scored 0.63693. The same start followed by sampled policy gradients scored 0.63650. The exact-minus-sampled difference was +0.00043 [−0.00447, +0.00517]. With distractors it was −0.00098 [−0.00911, +0.00669]. Neither interval establishes an advantage or equivalence.

[Protocol](protocol.md) · [Scores and confidence intervals](results.md) · [Paired data](summary.json) · [Random and final-supervised comparisons](../acquisition_sampled_20261213/verified.md) · [Common-clock control replay](../acquisition_clock_controls_20261213/README.md)

## What changed?

The previous 16 controls included policy gradients from random and final-supervised starts. Neither shared the most successful clean policy's mixed-supervised start. We added that continuation for both renderings with all three fitted pairs. Both procedures use the current selector's later decisions. One sums over reachable memories with exact DP, while the other samples 16 trajectories per history using REINFORCE and a leave-one-out baseline. The comparison isolates the gradient estimator at matched selector linear compute. Neither procedure freezes the survivors.

| Mixed observed-future continuation | Clean, lower / unresolved / higher | Distractors, lower / unresolved / higher |
|---|---:|---:|
| Final supervision then exact DP, original reference | 15 / 2 / 0 | 3 / 14 / 0 |
| Mixed supervision then exact DP, exploratory | 16 / 1 / 0 | 5 / 12 / 0 |

Counts refer to 17 trained configurations, including several starts or feedback schedules of the same method. They exclude generic rules, other exact DP configurations and the unbounded world model. Each lower or higher result requires its own paired interval to exclude zero. The two unresolved clean comparisons for the original reference are the sampled policies from the two supervised starts. On distractors the reference improved on its original supervised checkpoint and both PaFu-KV adaptations. No exact variant beat all controls on either rendering. Imitation uses full-prefix output targets. The PaFu-KV adaptations have different training costs and inputs.

The two matched policies selected different final pairs in 220 of 288 clean and 239 of 288 distractor evaluations across the fits. Similar errors can coexist with very different retention decisions. The gradient estimator alone cannot account for the earlier ranking. The current evidence supports a conditional advantage over some training targets. It gives no general forecast advantage for exact credit, and no physical-success comparison.

## Checks and scope

Torch H200 array 26525997 completed all six [training jobs](../../torch/acquisition_mixed_start.sbatch) with zero exit codes. The [local analysis](../../scripts/aggregate_results/acquisition_mixed_start.py) checked the original supervised checkpoint hashes, input hashes, training order, validation clocks, full 16-control panel and the new [sampled continuation](../../scripts/train_scorer/acquisition_mixed_start.py). Each fit used two historical and four recent observations, 1,350 updates, 2,880 training episodes per epoch, and the final checkpoint, with greedy deployment. The direct and factorized scorers selected the same terminal pairs. A [second local check](../acquisition_clock_controls_20261213/verification.json) decoded all 1,728 terminal predictions from the three sampled-start conditions and reproduced their MSEs to within 0.00000071.

This post hoc test used the same 32 development families, each with three siblings, for three fitted pairs (17, 113), (29, 127), (43, 149). The 20,000 paired family draws retain all siblings and fits. Intervals are conditional on the fitted models and unadjusted for multiple comparisons. No independent confirmation data were used.
