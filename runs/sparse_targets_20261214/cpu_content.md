# Does the model recover differences between physical outcomes?

[Plan](content_plan.md) · [Replay code](../../scripts/aggregate_results/sparse_targets_content.py)

Each group has three histories with the same recorded commands and recent images, but different outcomes. A model that ignores the differences in earlier observations must give the same prediction to each sibling. The model can still change the common part of its forecast. All metrics are +6 and +12 feature MSE at the last query on the 192-step extension.

For each sibling let e be its predicted minus measured outcome vector. The shared error is the squared norm of the within-family mean of e divided by its dimension. The centered error is MSE after subtracting that mean from each error. These components add exactly to the total within each family. Centered error measures recovery of sibling differences. Neither component measures executed success.

| Training condition | Total MSE | Shared | Centered | Correct − swapped MSE [95%] |
|---|---:|---:|---:|---:|
| Recent only | 0.56149 | 0.17019 | 0.39130 | — |
| World model with memory masked | 0.61737 | 0.22607 | 0.39130 | +0.00000 [+0.00000, +0.00000] |
| Full archive | 0.48651 | 0.25164 | 0.23488 | -0.51903 [-0.60534, -0.43405] |
| Supervised · 4 · observed | 0.47801 | 0.20839 | 0.26962 | -0.30730 [-0.35389, -0.26246] |
| Supervised · 4 · imitation | 0.48340 | 0.21488 | 0.26852 | -0.30483 [-0.35054, -0.26110] |
| Random · 4 · observed | 0.50609 | 0.21588 | 0.29021 | -0.25159 [-0.29000, -0.21497] |
| Random · 4 · imitation | 0.51031 | 0.21730 | 0.29301 | -0.24055 [-0.28552, -0.19971] |

The swap substitutes the other two siblings' visual features at exactly the same selected times, averaging their losses. Correct minus swapped below zero indicates a benefit from the correct visual content. The wrong history may actively mislead the model. Keeping the selected indices can preserve information about which history was encountered. The empty control is invariant to replacement.

| Observed − imitation | Total [95%] | Shared [95%] | Centered [95%] |
|---|---:|---:|---:|
| [Supervised · 4](warm4_content.json) | -0.00539 [-0.02163, +0.01103] | -0.00649 [-0.01595, +0.00218] | +0.00110 [-0.01071, +0.01304] |
| [Random · 4](cold4_content.json) | -0.00422 [-0.02330, +0.01598] | -0.00142 [-0.01292, +0.01003] | -0.00280 [-0.02088, +0.01533] |

| Training condition | Correct minus masked MSE [95%] | Shared [95%] | Centered [95%] |
|---|---:|---:|---:|
| Supervised · 4 · observed | -0.13936 [-0.16474, -0.11433] | -0.01768 [-0.03340, -0.00220] | -0.12168 [-0.14379, -0.09941] |
| Supervised · 4 · imitation | -0.13397 [-0.16388, -0.10466] | -0.01119 [-0.03131, +0.00890] | -0.12278 [-0.14419, -0.10076] |
| Random · 4 · observed | -0.11129 [-0.13501, -0.08912] | -0.01019 [-0.02893, +0.00834] | -0.10109 [-0.12055, -0.08223] |
| Random · 4 · imitation | -0.10707 [-0.13561, -0.07972] | -0.00878 [-0.02701, +0.00950] | -0.09829 [-0.11854, -0.07905] |

Paired intervals use 20,000 bootstrap draws of 32 physical families, preserving siblings and all three fits together. The comparisons condition on fitted parameters. No confirmation trajectories or policy updates. The full-context and empty comparisons change the amount of information available at execution. They are diagnostic controls.
