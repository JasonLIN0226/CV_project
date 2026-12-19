# Exploratory · Which observations share the two slots?

Original development histories only. 9 matched seed combinations per listed rendering. This diagnostic was chosen after inspecting the first clean result. It uses fixed final predictions and evaluation-only display times. No policy was refit and no forecast recomputed.

Each display lasts three frames. The [prior frozen A6 diagnostic](../acquisition_pusht_20261212/cue_count.md) found a lower average final loss for pairs with one display frame than pairs with two. A hit on its own cannot distinguish these outcomes.

| Rendering | Feedback | Schedule | None | One | Two | Mean gap in frames |
|---|---|---|---:|---:|---:|---:|
| v5b | terminal | native | 17.0% | 42.9% | 40.0% | 9.76 |
| v5b | terminal | increasing | 0.0% | 100.0% | 0.0% | 17.94 |
| v5b | terminal | shuffled | 0.0% | 100.0% | 0.0% | 18.32 |
| v5b | mixed | native | 11.3% | 32.6% | 56.0% | 9.46 |
| v5b | mixed | increasing | 0.0% | 92.4% | 7.6% | 21.45 |
| v5b | mixed | shuffled | 0.7% | 83.3% | 16.0% | 16.34 |
| v5c | terminal | native | 5.0% | 25.0% | 70.0% | 5.81 |
| v5c | terminal | increasing | 3.8% | 33.1% | 63.1% | 8.45 |
| v5c | terminal | shuffled | 4.1% | 22.6% | 73.4% | 5.74 |
| v5c | mixed | native | 4.5% | 26.3% | 69.2% | 6.42 |
| v5c | mixed | increasing | 4.4% | 38.1% | 57.5% | 11.67 |
| v5c | mixed | shuffled | 4.1% | 18.8% | 77.2% | 5.42 |

### Contribution from trajectories changing from two display frames to one

Subtract each control from increasing delay. A trajectory in this subgroup contributes its observed loss difference. All others contribute zero. Summing all nine subgroup contributions recovers the overall contrast. Negative indicates lower error for increasing delay. The intervals resample 32 physical families, preserving siblings and fixed seeds.

| Rendering | Feedback | Control | Share changing 2 → 1 | Total Δ final MSE | 2 → 1 contribution to Δ final MSE |
|---|---|---|---:|---:|---:|
| v5b | terminal | native | 40.0% | -0.087253 [-0.107560, -0.067366] | -0.053144 [-0.068401, -0.038325] |
| v5b | terminal | shuffled | 0.0% | +0.001908 [-0.002958, +0.007882] | +0.000000 [+0.000000, +0.000000] |
| v5b | mixed | native | 50.3% | -0.077168 [-0.095200, -0.058401] | -0.059147 [-0.073423, -0.044497] |
| v5b | mixed | shuffled | 14.2% | -0.012067 [-0.022389, -0.002286] | -0.017060 [-0.024073, -0.010968] |
| v5c | terminal | native | 20.0% | -0.006374 [-0.013293, +0.000447] | -0.002843 [-0.007125, +0.001213] |
| v5c | terminal | shuffled | 20.9% | -0.005239 [-0.011853, +0.001613] | -0.006023 [-0.010595, -0.001620] |
| v5c | mixed | native | 24.9% | -0.007112 [-0.014650, -0.000063] | -0.007404 [-0.013042, -0.002429] |
| v5c | mixed | shuffled | 24.8% | -0.008162 [-0.017670, +0.000475] | -0.010477 [-0.017569, -0.004239] |

Membership depends on both selectors. Retained ages, companion content and error difficulty can all vary with membership. The decomposition describes how the difference is distributed. It cannot determine whether a second display frame caused a forecast to worsen.
