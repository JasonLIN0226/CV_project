# Does fixed-survivor initialization transfer to the frozen A6 reader?

[Protocol](protocol.md) · [Raw and standardized scores, horizons, seed means and all contrasts](summary.json)

Development only. Lower standardized +6/+12 MSE is better. The earlier control is twenty frames before the final query. Each comparison uses the same frozen reader and two historical slots except the recent-only and full-history references. The warm policy receives extra supervised updates.

| Policy | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| Cold DP | 0.530858 | 0.496255 | 0.887167 | 0.822493 |
| Fixed-survivor start | 0.458160 | 0.494881 | 0.926307 | 0.827962 |
| Warm DP | 0.451095 | 0.471700 | 0.916606 | 0.829651 |
| reservoir | 0.652191 | 0.624381 | 0.870283 | 0.821588 |
| fifo | 0.675443 | 0.643897 | 0.852589 | 0.819998 |
| first | 0.681029 | 0.650004 | 0.846831 | 0.820382 |
| spread | 0.680274 | 0.648154 | 0.860513 | 0.817859 |
| Max-distance | 0.461111 | 0.560353 | 0.925451 | 0.813531 |
| masked | 0.654614 | 0.617372 | 0.833295 | 0.798639 |
| refined_swap | 0.672419 | 0.641468 | 0.886226 | 0.818126 |
| Recent only | 0.615466 | 0.561488 | 0.769168 | 0.749243 |
| Full history | 0.430916 | 0.460994 | 1.025327 | 0.919532 |

Differences subtract the second policy. A negative interval favors the first. The 95% intervals resample 32 physical families, conditional on three fixed seed pairs. Contrasts are exploratory and unadjusted.

| Difference | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| Warm DP minus Cold DP | -0.079763 [-0.104663, -0.054473] | -0.024555 [-0.040096, -0.009673] | +0.029439 [+0.006133, +0.051976] | +0.007158 [-0.001631, +0.016890] |
| Warm DP minus Fixed-survivor start | -0.007065 [-0.015678, +0.001872] | -0.023181 [-0.040331, -0.007247] | -0.009701 [-0.022897, +0.001824] | +0.001689 [-0.004262, +0.007569] |
| Fixed-survivor start minus Cold DP | -0.072698 [-0.097520, -0.048259] | -0.001374 [-0.022000, +0.021066] | +0.039140 [+0.014363, +0.063113] | +0.005468 [-0.004479, +0.016385] |
| Cold DP minus archived | -0.000000 [-0.000000, +0.000000] | -0.000000 [-0.000000, +0.000000] | -0.000000 [-0.000000, +0.000000] | -0.000000 [-0.000000, +0.000000] |
| Warm DP minus reservoir | -0.201096 [-0.236631, -0.166178] | -0.152682 [-0.182241, -0.123594] | +0.046322 [+0.017385, +0.073892] | +0.008063 [-0.010034, +0.026765] |
| Warm DP minus fifo | -0.224348 [-0.262100, -0.186100] | -0.172197 [-0.205405, -0.139694] | +0.064017 [+0.025582, +0.099858] | +0.009653 [-0.015133, +0.033782] |
| Warm DP minus first | -0.229934 [-0.270412, -0.189794] | -0.178305 [-0.214516, -0.142350] | +0.069774 [+0.033939, +0.103369] | +0.009269 [-0.011865, +0.031280] |
| Warm DP minus spread | -0.229179 [-0.269050, -0.189548] | -0.176454 [-0.210935, -0.142811] | +0.056093 [+0.017792, +0.091598] | +0.011792 [-0.011177, +0.034713] |
| Warm DP minus Max-distance | -0.010017 [-0.029384, +0.006986] | -0.088653 [-0.128050, -0.050330] | -0.008846 [-0.026555, +0.008697] | +0.016120 [-0.000329, +0.035815] |
| Warm DP minus Recent only | -0.164371 [-0.194088, -0.132728] | -0.089788 [-0.115564, -0.064165] | +0.147438 [+0.127336, +0.166803] | +0.080408 [+0.064789, +0.097899] |
| Warm DP minus Full history | +0.020179 [-0.001727, +0.039607] | +0.010706 [-0.012266, +0.034609] | -0.108721 [-0.126374, -0.091734] | -0.089881 [-0.107811, -0.071188] |
| Warm DP minus masked | -0.203520 [-0.240705, -0.165866] | -0.145672 [-0.176678, -0.115616] | +0.083311 [+0.053044, +0.112833] | +0.031012 [+0.009826, +0.052951] |
| Warm DP minus refined_swap | -0.221325 [-0.269216, -0.175448] | -0.169768 [-0.212408, -0.128548] | +0.030380 [-0.005170, +0.064355] | +0.011525 [-0.008092, +0.033344] |
| Warm DP minus refined_stochastic | +0.002583 [+0.000921, +0.004412] | -0.001082 [-0.003964, +0.001606] | -0.001176 [-0.002780, +0.000244] | +0.000466 [-0.000624, +0.001657] |

**v5b**. The reloaded cold checkpoint changed 0 of 576 greedy pairs across both queries.
Warm DP terminal MSE was lower than the cold start.
Warm DP terminal MSE was inconclusive against the supervised start.

**v5c**. The reloaded cold checkpoint changed 0 of 576 greedy pairs across both queries.
Warm DP terminal MSE was lower than the cold start.
Warm DP terminal MSE was lower than the supervised start.
