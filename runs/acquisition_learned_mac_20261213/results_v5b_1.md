# Interim MPS target comparison · Clean

[Protocol](protocol.md) · [Paired effects and fit receipts](summary_v5b_1.json)

1 of 3 seed pairs. Both selectors started from the same random weights and trained for 1,350 exact DP updates on Apple MPS. CPU evaluation uses the same frozen world model and observed futures for both arms. No other training hardware enters the estimates.

Lower MSE is better. Negative differences favor observed futures. Mixed averages the final query and the mean over earlier queries, each measured at +6 and +12. Greedy mixed MSE on distractors is primary. Clean, component and stochastic results are secondary.

| Forecast MSE | Observed | Imitation | Observed − imitation [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.698972 | 0.674764 | +0.024208 [-0.001762, +0.048737] |
| Greedy earlier | 0.853320 | 0.887774 | -0.034454 [-0.060987, -0.010443] |
| Greedy final | 0.544625 | 0.461755 | +0.082870 [+0.047549, +0.117721] |
| Stochastic final | 0.545466 | 0.461958 | +0.083509 [+0.048596, +0.117649] |

## Seed pairs

| World model | Selector | Forecast MSE | Observed | Imitation | Difference |
|---:|---:|---|---:|---:|---:|
| 29 | 127 | Greedy mixed | 0.698972 | 0.674764 | +0.024208 |
| 29 | 127 | Greedy earlier | 0.853320 | 0.887774 | -0.034454 |
| 29 | 127 | Greedy final | 0.544625 | 0.461755 | +0.082870 |
| 29 | 127 | Stochastic final | 0.545466 | 0.461958 | +0.083509 |

Paired 95% percentile intervals resample 32 reused development families 20,000 times with seed 65433. Three siblings and all fitted seeds are averaged within family. Intervals condition on these fits and are unadjusted. This study measures forecasts only.
