# Does the model recover differences between physical outcomes?

[Plan](content_plan.md) · [Replay code](../../scripts/aggregate_results/sparse_targets_content.py)

Each group has three histories with the same recorded commands and recent images, but different outcomes. A model that ignores the differences in earlier observations must give the same prediction to each sibling. The model can still change the common part of its forecast. All metrics are +6 and +12 feature MSE at the last query on the 192-step extension.

For each sibling let e be its predicted minus measured outcome vector. The shared error is the squared norm of the within-family mean of e divided by its dimension. The centered error is MSE after subtracting that mean from each error. These components add exactly to the total within each family. Centered error measures recovery of sibling differences. Neither component measures executed success.

| Training condition | Total MSE | Shared | Centered | Correct − swapped MSE [95%] |
|---|---:|---:|---:|---:|
| Recent only | 0.56149 | 0.17019 | 0.39130 | — |
| World model with memory masked | 0.61737 | 0.22607 | 0.39130 | +0.00000 [+0.00000, +0.00000] |
| Full archive | 0.48651 | 0.25164 | 0.23488 | -0.51903 [-0.60534, -0.43405] |
| Supervised · 16 · observed | 0.48777 | 0.21160 | 0.27616 | -0.29058 [-0.33658, -0.24794] |
| Supervised · 16 · imitation | 0.47074 | 0.20847 | 0.26227 | -0.30480 [-0.35512, -0.25865] |
| Random · 16 · observed | 0.50197 | 0.21498 | 0.28699 | -0.25850 [-0.30073, -0.21838] |
| Random · 16 · imitation | 0.52275 | 0.21686 | 0.30589 | -0.22026 [-0.26313, -0.18184] |
| Supervised · 4 · observed | 0.47801 | 0.20839 | 0.26962 | -0.30730 [-0.35389, -0.26246] |
| Supervised · 4 · imitation | 0.48340 | 0.21488 | 0.26852 | -0.30483 [-0.35054, -0.26110] |
| Random · 4 · observed | 0.50609 | 0.21588 | 0.29021 | -0.25159 [-0.29000, -0.21497] |
| Random · 4 · imitation | 0.51031 | 0.21730 | 0.29301 | -0.24055 [-0.28552, -0.19971] |

The swap substitutes the other two siblings' visual features at exactly the same selected times, averaging their losses. Correct minus swapped below zero indicates a benefit from the correct visual content. The wrong history may actively mislead the model. Keeping the selected indices can preserve information about which history was encountered. The empty control is invariant to replacement.

| Observed − imitation | Total [95%] | Shared [95%] | Centered [95%] |
|---|---:|---:|---:|
| [Supervised · 16](mixed16_content.json) | +0.01703 [+0.00204, +0.03164] | +0.00314 [-0.00654, +0.01251] | +0.01390 [+0.00510, +0.02302] |
| [Random · 16](cold16_content.json) | -0.02078 [-0.04254, -0.00057] | -0.00188 [-0.01034, +0.00628] | -0.01890 [-0.03753, -0.00184] |
| [Supervised · 4](warm4_content.json) | -0.00539 [-0.02163, +0.01103] | -0.00649 [-0.01595, +0.00218] | +0.00110 [-0.01071, +0.01304] |
| [Random · 4](cold4_content.json) | -0.00422 [-0.02330, +0.01598] | -0.00142 [-0.01292, +0.01003] | -0.00280 [-0.02088, +0.01533] |

| Training condition | Correct minus masked MSE [95%] | Shared [95%] | Centered [95%] |
|---|---:|---:|---:|
| Supervised · 16 · observed | -0.12960 [-0.15670, -0.10254] | -0.01447 [-0.03096, +0.00261] | -0.11514 [-0.13814, -0.09297] |
| Supervised · 16 · imitation | -0.14664 [-0.17492, -0.11925] | -0.01760 [-0.03464, -0.00104] | -0.12903 [-0.15245, -0.10573] |
| Random · 16 · observed | -0.11540 [-0.13994, -0.09210] | -0.01109 [-0.02872, +0.00557] | -0.10431 [-0.12445, -0.08447] |
| Random · 16 · imitation | -0.09463 [-0.11893, -0.07132] | -0.00922 [-0.02600, +0.00702] | -0.08541 [-0.10539, -0.06650] |
| Supervised · 4 · observed | -0.13936 [-0.16474, -0.11433] | -0.01768 [-0.03340, -0.00220] | -0.12168 [-0.14379, -0.09941] |
| Supervised · 4 · imitation | -0.13397 [-0.16388, -0.10466] | -0.01119 [-0.03131, +0.00890] | -0.12278 [-0.14419, -0.10076] |
| Random · 4 · observed | -0.11129 [-0.13501, -0.08912] | -0.01019 [-0.02893, +0.00834] | -0.10109 [-0.12055, -0.08223] |
| Random · 4 · imitation | -0.10707 [-0.13561, -0.07972] | -0.00878 [-0.02701, +0.00950] | -0.09829 [-0.11854, -0.07905] |

Paired intervals use 20,000 bootstrap draws of 32 physical families, preserving siblings and all three fits together. The comparisons condition on fitted parameters. No confirmation trajectories or policy updates. The full-context and empty comparisons change the amount of information available at execution. They are diagnostic controls.
