# Complete MPS target comparison · Distractors

[Protocol](protocol.md) · [Paired effects and fit receipts](summary_v5c_3.json)

3 of 3 seed pairs. Both selectors started from the same random weights and trained for 1,350 exact DP updates on Apple MPS. CPU evaluation uses the same frozen world model and observed futures for both arms. No other training hardware enters the estimates.

Lower MSE is better. Negative differences favor observed futures. Mixed averages the final query and the mean over earlier queries, each measured at +6 and +12. Greedy mixed MSE on distractors is primary. Clean, component and stochastic results are secondary.

The primary target comparison is inconclusive.

| Forecast MSE | Observed | Imitation | Observed − imitation [95%] |
|---|---:|---:|---:|
| Greedy mixed | 0.664807 | 0.667566 | -0.002759 [-0.009871, +0.004283] |
| Greedy earlier | 0.827676 | 0.829324 | -0.001648 [-0.005845, +0.002582] |
| Greedy final | 0.501937 | 0.505807 | -0.003870 [-0.018355, +0.010076] |
| Stochastic final | 0.501789 | 0.505749 | -0.003961 [-0.018630, +0.010235] |

## Seed pairs

| World model | Selector | Forecast MSE | Observed | Imitation | Difference |
|---:|---:|---|---:|---:|---:|
| 29 | 127 | Greedy mixed | 0.662441 | 0.668256 | -0.005815 |
| 29 | 127 | Greedy earlier | 0.827118 | 0.830435 | -0.003317 |
| 29 | 127 | Greedy final | 0.497764 | 0.506076 | -0.008312 |
| 29 | 127 | Stochastic final | 0.497982 | 0.504986 | -0.007003 |
| 43 | 149 | Greedy mixed | 0.659294 | 0.664205 | -0.004912 |
| 43 | 149 | Greedy earlier | 0.825347 | 0.827714 | -0.002366 |
| 43 | 149 | Greedy final | 0.493240 | 0.500697 | -0.007458 |
| 43 | 149 | Stochastic final | 0.492375 | 0.500881 | -0.008505 |
| 17 | 113 | Greedy mixed | 0.672686 | 0.670236 | +0.002450 |
| 17 | 113 | Greedy earlier | 0.830564 | 0.829824 | +0.000740 |
| 17 | 113 | Greedy final | 0.514808 | 0.510648 | +0.004160 |
| 17 | 113 | Stochastic final | 0.515008 | 0.511382 | +0.003627 |

Paired 95% percentile intervals resample 32 reused development families 20,000 times with seed 65433. Three siblings and all fitted seeds are averaged within family. Intervals condition on these fits and are unadjusted. This study measures forecasts only.
