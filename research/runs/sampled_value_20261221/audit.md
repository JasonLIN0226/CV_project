# Single-deletion replay on fetch/pickup

Four records per fixture across 64 fixtures, three frozen seeds and zero-based decision times 0, 7, 13. FetchSlide uses the first four inventories of each fixture. LIBERO uses all four variants and averages failure over three late goals. These are descriptive counts with repeated fixtures.

Each method follows its own greedy prefix. We force each legal deletion once and replay the same frozen policy greedily to the end. Future observations and outcomes are partially hidden at the decision. Realized losses on these records need not equal conditional expected costs or values under stochastic continuation. No evaluation outcome updates the policy.

## Ranking

A decision is nontrivial when terminal losses differ across branches. Best means the chosen branch attained the minimum, including ties. The two best columns condition on nontrivial decisions. Pair accuracy counts strict realized rankings only, with half credit for predicted ties. Relative MAE averages the absolute error of each unordered pair's cost difference over all decisions, including ties. A dash means no unequal branches.

| Method | Clock | Nontrivial / total | Critic best % | Policy best % | Pair accuracy % | Relative MAE |
|---|---|---:|---:|---:|---:|---:|
| ac | All | 729 / 2304 | 69.14 | 69.55 | 68.11 | 0.24055 |
| ac | 0 | 84 / 768 | 60.71 | 51.19 | 59.52 | 0.08967 |
| ac | 7 | 284 / 768 | 67.61 | 70.42 | 68.31 | 0.28215 |
| ac | 13 | 361 / 768 | 72.30 | 73.13 | 69.94 | 0.34982 |
| fqi | All | 694 / 2304 | 76.51 | 76.51 | 74.35 | 0.22049 |
| fqi | 0 | 84 / 768 | 54.76 | 54.76 | 55.36 | 0.09194 |
| fqi | 7 | 272 / 768 | 79.04 | 79.04 | 79.23 | 0.25811 |
| fqi | 13 | 338 / 768 | 79.88 | 79.88 | 75.15 | 0.31141 |
| corrected | All | 989 / 2304 | 69.67 | 85.14 | 70.48 | 0.34510 |
| corrected | 0 | 122 / 768 | 70.49 | 77.05 | 70.08 | 0.14377 |
| corrected | 7 | 396 / 768 | 72.98 | 83.59 | 68.18 | 0.40758 |
| corrected | 13 | 471 / 768 | 66.67 | 88.54 | 72.51 | 0.48393 |

## All audited decisions

Regret is realized loss above the best single fork at that prefix. The gap subtracts the loss of the minimum-score critic action from that of the deployed action. Positive values favor the critic for that one decision. Fitted Q deploys its critic. Counts show terminal memory requests and distinct evaluations after sharing within each fit.

| Method | Choices agree % | Policy regret | Critic regret | Gap | Requests | Scored |
|---|---:|---:|---:|---:|---:|---:|
| ac | 78.26 | 0.09635 | 0.09766 | -0.00130 | 6,912 | 3,612 |
| fqi | 100.00 | 0.07075 | 0.07075 | +0.00000 | 6,912 | 3,333 |
| corrected | 48.83 | 0.06380 | 0.13021 | -0.06641 | 6,912 | 3,468 |
