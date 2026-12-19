# Matched training on the histories a world model will receive

**Training on histories from either learned policy beat the fixed FIFO and reservoir mixture at the final query. Neither has established a forecast advantage over the other.** We froze the original short-context backbone and both policies. Each row below starts with the same full-history-trained adapter. The two updated arms take the same 450 minibatch steps on recorded futures. Their training memories differ. Each system is evaluated on its own policy's two slots.

| Selector training target | PushT variant | Original final MSE | After fixed contexts | After own contexts | Own minus fixed [95%] |
|---|---|---:|---:|---:|---:|
| Observed future | Distractors | 0.4963 | 0.5117 | 0.4552 | −0.0565 [−0.0798, −0.0334] |
| Full-forecast imitation | Distractors | 0.5023 | 0.5162 | 0.4609 | −0.0553 [−0.0761, −0.0336] |
| Observed future | Clean | 0.5309 | 0.6695 | 0.6018 | −0.0677 [−0.0889, −0.0482] |
| Full-forecast imitation | Clean | 0.5447 | 0.6782 | 0.6122 | −0.0660 [−0.0917, −0.0428] |

The clean system's final accuracy degraded relative to leaving its adapter unchanged. On the distractor variant, adaptation improved final scores against both the original adapter and equally updated empty controls. The difference between the two independently adapted selectors was −0.00575 [−0.02524, +0.01290] on distractors and −0.01047 [−0.02816, +0.01033] on clean. All four comparisons holding the world model fixed within each variant also included zero. An exploratory check swapped the two learned policies during adapter training while fixing the deployment policy. Averaged over deployments, the difference between training on the same versus the other learned policy was −0.00121 [−0.00305, +0.00061] with distractors and +0.00003 [−0.00173, +0.00178] on clean. These data do not establish an advantage for matching the exact selector.

**Earlier predictions need a different interpretation.** Against the unchanged system, the observed-target selector's earlier error fell from 0.8225 to 0.7010 with distractors. But training the same adapter with masked slots reached 0.6726. Matching the selector's histories therefore cannot explain the earlier recovery by itself. One other limitation is that the mixture of FIFO and reservoir training is only one fixed-policy control. The frozen observed and imitation policies each provide different histories from that mixture. No result here establishes the need to keep changing the selector during training.

## Evidence

[Design](protocol.md) · [Post-fit cue diagnostic](content.md) · [All contrasts and both clocks](results.md) · [Individual seed estimates](paired.json) · [Prior greedy and stochastic comparison](../acquisition_adaptation_20261213/results.md) · [Hardware-matched initialization](../acquisition_imitation_20261212_matched/results.md)

Torch array 26495098 completed all six tasks. Within each task both selectors and all adapter fits used one CPU allocation. Predictions for the repeated observed and fixed adapter fits matched the earlier array 26494845 exactly. Every updated adapter used 57,600 paired-clock corrections and 5,760 frozen backbone calls during training. Each greedy memory holds two 528-byte slots in addition to the common recent stream. The imitation objective is a full-forecast target adaptation inspired by Learning-to-Memorize. All new adapter fits use observed futures. Evaluation resamples 32 development families, with siblings and three fixed fitted seed pairs kept together. No fresh evaluation families, cue annotations for fitting or physical-task results enter this comparison.
