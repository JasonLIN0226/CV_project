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
| v5c | terminal | native | 14.6% | 34.4% | 51.0% | 8.19 |
| v5c | terminal | increasing | 4.2% | 28.1% | 67.7% | 6.03 |
| v5c | terminal | shuffled | 3.1% | 26.0% | 70.8% | 5.21 |
| v5c | mixed | native | 12.5% | 32.3% | 55.2% | 10.28 |
| v5c | mixed | increasing | 2.1% | 32.3% | 65.6% | 9.36 |
| v5c | mixed | shuffled | 4.2% | 17.7% | 78.1% | 4.93 |

### Contribution from trajectories changing from two display frames to one

Subtract each control from increasing delay. A trajectory in this subgroup contributes its observed loss difference. All others contribute zero. Summing all nine subgroup contributions recovers the overall contrast. Negative indicates lower error for increasing delay. The intervals resample 32 physical families, preserving siblings and fixed seeds.

| Rendering | Feedback | Control | Share changing 2 → 1 | Total Δ final MSE | 2 → 1 contribution to Δ final MSE |
|---|---|---|---:|---:|---:|
| v5b | terminal | native | 52.1% | -0.077732 [-0.109934, -0.046098] | -0.073374 [-0.102125, -0.046375] |
| v5b | terminal | shuffled | 0.0% | +0.001773 [-0.005388, +0.009623] | +0.000000 [+0.000000, +0.000000] |
| v5b | mixed | native | 86.5% | -0.089994 [-0.120007, -0.061620] | -0.095912 [-0.124022, -0.069875] |
| v5b | mixed | shuffled | 11.5% | -0.014489 [-0.045284, +0.012909] | -0.020293 [-0.043194, -0.003168] |
| v5c | terminal | native | 10.4% | -0.024057 [-0.051969, +0.002692] | -0.003046 [-0.008256, +0.001063] |
| v5c | terminal | shuffled | 17.7% | -0.012043 [-0.035525, +0.008544] | -0.010608 [-0.021542, -0.001662] |
| v5c | mixed | native | 9.4% | -0.033715 [-0.055334, -0.013714] | -0.007003 [-0.013955, -0.001554] |
| v5c | mixed | shuffled | 21.9% | -0.012796 [-0.033438, +0.006413] | -0.012541 [-0.025889, -0.001224] |

Membership depends on both selectors. Retained ages, companion content and error difficulty can all vary with membership. The decomposition describes how the difference is distributed. It cannot determine whether a second display frame caused a forecast to worsen.
