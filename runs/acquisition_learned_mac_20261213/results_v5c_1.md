# Interim MPS target comparison · Distractors

[Protocol](protocol.md) · [Paired effects and fit receipts](summary_v5c_1.json)

1 of 3 seed pairs. Both selectors started from the same random weights and trained for 1,350 exact DP updates on Apple MPS. CPU evaluation uses the same frozen world model and observed futures for both arms. No other training hardware enters the estimates.

Lower MSE is better. Negative differences favor observed futures. Mixed averages the final query and the mean over earlier queries, each measured at +6 and +12. Greedy mixed MSE on distractors is primary. Clean, component and stochastic results are secondary.

| Forecast MSE | Observed | Imitation | Observed − imitation [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.662441 | 0.668256 | -0.005815 [-0.016326, +0.004317] |
| Greedy earlier | 0.827118 | 0.830435 | -0.003317 [-0.010114, +0.003947] |
| Greedy final | 0.497764 | 0.506076 | -0.008312 [-0.027655, +0.010150] |
| Stochastic final | 0.497982 | 0.504986 | -0.007003 [-0.026040, +0.011152] |

## Seed pairs

| World model | Selector | Forecast MSE | Observed | Imitation | Difference |
|---:|---:|---|---:|---:|---:|
| 29 | 127 | Greedy mixed | 0.662441 | 0.668256 | -0.005815 |
| 29 | 127 | Greedy earlier | 0.827118 | 0.830435 | -0.003317 |
| 29 | 127 | Greedy final | 0.497764 | 0.506076 | -0.008312 |
| 29 | 127 | Stochastic final | 0.497982 | 0.504986 | -0.007003 |

Paired 95% percentile intervals resample 32 reused development families 20,000 times with seed 65433. Three siblings and all fitted seeds are averaged within family. Intervals condition on these fits and are unadjusted. This study measures forecasts only.
