# Exploratory · Which observations share the two slots?

Original development histories only. 1 matched seed combinations per listed rendering. This diagnostic was chosen after inspecting the first clean result. It uses fixed final predictions and evaluation-only display times. No policy was refit and no forecast recomputed.

Each display lasts three frames. The [prior frozen A6 diagnostic](../acquisition_pusht_20261212/cue_count.md) found a lower average final loss for pairs with one display frame than pairs with two. A hit on its own cannot distinguish these outcomes.

| Rendering | Feedback | Schedule | None | One | Two | Mean gap in frames |
|---|---|---|---:|---:|---:|---:|
| v5b | terminal | native | 9.4% | 38.5% | 52.1% | 6.21 |
| v5b | terminal | increasing | 0.0% | 100.0% | 0.0% | 18.54 |
| v5b | terminal | shuffled | 0.0% | 100.0% | 0.0% | 19.44 |
| v5b | mixed | native | 0.0% | 9.4% | 90.6% | 3.28 |
| v5b | mixed | increasing | 0.0% | 94.8% | 5.2% | 18.10 |
| v5b | mixed | shuffled | 0.0% | 85.4% | 14.6% | 16.91 |

### Contribution from trajectories changing from two display frames to one

Subtract each control from increasing delay. A trajectory in this subgroup contributes its observed loss difference. All others contribute zero. Summing all nine subgroup contributions recovers the overall contrast. Negative indicates lower error for increasing delay. The intervals resample 32 physical families, preserving siblings and fixed seeds.

| Rendering | Feedback | Control | Share changing 2 → 1 | Total Δ final MSE | 2 → 1 contribution to Δ final MSE |
|---|---|---|---:|---:|---:|
| v5b | terminal | native | 52.1% | -0.077732 [-0.109934, -0.046098] | -0.073374 [-0.102125, -0.046375] |
| v5b | terminal | shuffled | 0.0% | +0.001773 [-0.005388, +0.009623] | +0.000000 [+0.000000, +0.000000] |
| v5b | mixed | native | 86.5% | -0.089994 [-0.120007, -0.061620] | -0.095912 [-0.124022, -0.069875] |
| v5b | mixed | shuffled | 11.5% | -0.014489 [-0.045284, +0.012909] | -0.020293 [-0.043194, -0.003168] |

Membership depends on both selectors. Retained ages, companion content and error difficulty can all vary with membership. The decomposition describes how the difference is distributed. It cannot determine whether a second display frame caused a forecast to worsen.
