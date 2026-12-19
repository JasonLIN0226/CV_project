# Exploratory · Which observations share the two slots?

Original development histories only. 3 matched seed combinations per listed rendering. This diagnostic was chosen after inspecting the first clean result. It uses fixed final predictions and evaluation-only display times. No policy was refit and no forecast recomputed.

Each display lasts three frames. The [prior frozen A6 diagnostic](../acquisition_pusht_20261212/cue_count.md) found a lower average final loss for pairs with one display frame than pairs with two. A hit on its own cannot distinguish these outcomes.

| Rendering | Feedback | Schedule | None | One | Two | Mean gap in frames |
|---|---|---|---:|---:|---:|---:|
| v5b | terminal | native | 14.2% | 36.8% | 49.0% | 8.01 |
| v5b | terminal | increasing | 0.0% | 100.0% | 0.0% | 18.50 |
| v5b | terminal | shuffled | 0.0% | 100.0% | 0.0% | 17.58 |
| v5b | mixed | native | 12.5% | 16.3% | 71.2% | 5.43 |
| v5b | mixed | increasing | 0.0% | 91.7% | 8.3% | 20.41 |
| v5b | mixed | shuffled | 0.0% | 93.1% | 6.9% | 17.78 |
| v5c | terminal | native | 6.9% | 31.9% | 61.1% | 7.11 |
| v5c | terminal | increasing | 2.1% | 24.3% | 73.6% | 5.69 |
| v5c | terminal | shuffled | 2.4% | 22.2% | 75.3% | 5.33 |
| v5c | mixed | native | 6.9% | 33.3% | 59.7% | 8.21 |
| v5c | mixed | increasing | 5.9% | 23.6% | 70.5% | 8.01 |
| v5c | mixed | shuffled | 4.2% | 17.4% | 78.5% | 5.32 |

### Contribution from trajectories changing from two display frames to one

Subtract each control from increasing delay. A trajectory in this subgroup contributes its observed loss difference. All others contribute zero. Summing all nine subgroup contributions recovers the overall contrast. Negative indicates lower error for increasing delay. The intervals resample 32 physical families, preserving siblings and fixed seeds.

| Rendering | Feedback | Control | Share changing 2 → 1 | Total Δ final MSE | 2 → 1 contribution to Δ final MSE |
|---|---|---|---:|---:|---:|
| v5b | terminal | native | 49.0% | -0.087475 [-0.107562, -0.067281] | -0.066006 [-0.085000, -0.047193] |
| v5b | terminal | shuffled | 0.0% | +0.003426 [-0.002726, +0.009694] | +0.000000 [+0.000000, +0.000000] |
| v5b | mixed | native | 64.2% | -0.094946 [-0.120125, -0.069668] | -0.070042 [-0.088393, -0.051389] |
| v5b | mixed | shuffled | 4.9% | -0.002700 [-0.016527, +0.010643] | -0.007620 [-0.015527, -0.001562] |
| v5c | terminal | native | 11.8% | -0.016394 [-0.029840, -0.003495] | -0.003031 [-0.007227, +0.000303] |
| v5c | terminal | shuffled | 16.7% | -0.009573 [-0.022276, +0.003276] | -0.004512 [-0.009435, +0.000192] |
| v5c | mixed | native | 10.1% | -0.011397 [-0.025433, +0.002334] | -0.004845 [-0.011964, +0.001277] |
| v5c | mixed | shuffled | 15.3% | -0.001559 [-0.014268, +0.009776] | -0.009938 [-0.017142, -0.004200] |

Membership depends on both selectors. Retained ages, companion content and error difficulty can all vary with membership. The decomposition describes how the difference is distributed. It cannot determine whether a second display frame caused a forecast to worsen.
