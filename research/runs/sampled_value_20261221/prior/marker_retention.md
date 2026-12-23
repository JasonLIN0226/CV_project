# PushT marker retention at the final query

This post hoc check matches each pair of retained frame indices to the three annotated marker frames for the same validation video. The model predicts at every query. The reported MSE averages +6 and +12 at the last query only. A retained marker does not establish that the world model used it.

Counts correspond to seeds 17, 29 and 43, each with 96 videos. Pointwise 95% intervals resample 32 families jointly 20,000 times after averaging three siblings and three fits. The cached sampled, exact and imitation controls start from mixed supervision. The prior tuned fits identify the world model by the pinned adapter, variant and seed. The new fits also record the checkpoint digest.

The [initialized actor](protocol.md) uses the same 30-pass tuned checkpoint as the policy-gradient row, then adds three backward passes. The direct transfer uses only the three backward passes. Deployment combines the fitted residual with one eighth of the frozen initialization logits. This exploratory comparison changes training cost. The [paired report](results.md) accounts for both stages.

## Clean

| Policy | At least one (%) [95% CI] | Both (%) | Hits by seed | Final MSE |
|---|---:|---:|---|---:|
| Tuned policy gradient | 82.64 [78.82, 86.46] | 17.01 | 46, 96, 96 | 0.621619 |
| Direct transfer | 9.38 [4.51, 15.28] | 1.74 | 7, 12, 8 | 0.638460 |
| Actor with tuned initialization | 82.64 [78.82, 86.46] | 13.54 | 46, 96, 96 | 0.621189 |
| Cached sampled gradient | 75.35 [68.75, 81.25] | 0.00 | 70, 63, 84 | 0.609274 |
| Exact gradient | 82.29 [77.78, 86.46] | 0.00 | 91, 63, 83 | 0.613705 |
| Full-forecast imitation | 79.86 [73.61, 85.76] | 0.00 | 73, 74, 83 | 0.609865 |

| Actor | Comparator | Marker rate difference (pp) [95% CI] |
|---|---|---:|
| Direct transfer | Tuned policy gradient | -73.26 [-79.51, -66.32] |
| Direct transfer | Actor with tuned initialization | -73.26 [-79.51, -66.32] |
| Direct transfer | Cached sampled gradient | -65.97 [-73.26, -57.99] |
| Direct transfer | Exact gradient | -72.92 [-78.47, -67.01] |
| Direct transfer | Full-forecast imitation | -70.49 [-77.43, -63.54] |
| Actor with tuned initialization | Tuned policy gradient | +0.00 [+0.00, +0.00] |
| Actor with tuned initialization | Direct transfer | +73.26 [+66.32, +79.51] |
| Actor with tuned initialization | Cached sampled gradient | +7.29 [-0.00, +14.93] |
| Actor with tuned initialization | Exact gradient | +0.35 [-5.56, +6.60] |
| Actor with tuned initialization | Full-forecast imitation | +2.78 [-3.47, +9.38] |

## Distractors

| Policy | At least one (%) [95% CI] | Both (%) | Hits by seed | Final MSE |
|---|---:|---:|---|---:|
| Tuned policy gradient | 1.39 [0.00, 3.47] | 0.00 | 1, 2, 1 | 0.566126 |
| Direct transfer | 2.78 [0.35, 5.90] | 0.00 | 3, 2, 3 | 0.568538 |
| Actor with tuned initialization | 1.39 [0.00, 3.47] | 0.00 | 1, 2, 1 | 0.566178 |
| Cached sampled gradient | 2.78 [1.04, 4.86] | 0.00 | 5, 2, 1 | 0.565551 |
| Exact gradient | 1.39 [0.35, 2.78] | 0.00 | 3, 0, 1 | 0.565362 |
| Full-forecast imitation | 2.78 [0.69, 5.21] | 0.00 | 2, 2, 4 | 0.565588 |

| Actor | Comparator | Marker rate difference (pp) [95% CI] |
|---|---|---:|
| Direct transfer | Tuned policy gradient | +1.39 [-2.08, +4.86] |
| Direct transfer | Actor with tuned initialization | +1.39 [-2.08, +4.86] |
| Direct transfer | Cached sampled gradient | +0.00 [-3.12, +3.82] |
| Direct transfer | Exact gradient | +1.39 [-1.39, +4.86] |
| Direct transfer | Full-forecast imitation | +0.00 [-3.47, +3.82] |
| Actor with tuned initialization | Tuned policy gradient | +0.00 [+0.00, +0.00] |
| Actor with tuned initialization | Direct transfer | -1.39 [-4.86, +2.08] |
| Actor with tuned initialization | Cached sampled gradient | -1.39 [-3.82, +1.04] |
| Actor with tuned initialization | Exact gradient | +0.00 [-1.74, +2.08] |
| Actor with tuned initialization | Full-forecast imitation | -1.39 [-3.82, +1.04] |
