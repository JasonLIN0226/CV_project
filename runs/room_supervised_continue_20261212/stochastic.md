# AI2-THOR · Does stochastic deployment change the comparison?

Post-hoc diagnostic on the [same terminal-trained selectors](README.md). All four selectors use the archived frozen RGB reader and the same 720 development requests per task and seed. Greedy paths and scores were checked against every saved request.

Stochastic deployment samples each drop at temperature 1. Forward dynamic programming integrates all nine decisions exactly. Each final memory is scored before averaging, including the thresholded command and recorded simulator transition. Higher success and lower final Brier error are better.

## Cabinets and drawers

| Deployment | Selector | Success | Final Brier |
|---|---|---:|---:|
| greedy | Exact DP | 58.75% | 0.31240 |
| greedy | Matched CE | 63.33% | 0.28473 |
| greedy | Original-batch CE | 62.73% | 0.27359 |
| greedy | B0 | 63.66% | 0.28331 |
| stochastic | Exact DP | 59.50% | 0.30617 |
| stochastic | Matched CE | 57.10% | 0.27129 |
| stochastic | Original-batch CE | 57.05% | 0.27102 |
| stochastic | B0 | 57.04% | 0.27137 |

| Deployment | Contrast | Success, points [95%] | Brier change [95%] |
|---|---|---:|---:|
| greedy | DP − Matched CE | -4.58 [-7.08, -1.94] | +0.02767 [+0.00377, +0.06074] |
| greedy | DP − B0 | -4.91 [-6.57, -3.66] | +0.02909 [+0.00603, +0.05215] |
| greedy | DP − Original-batch CE | -3.98 [-7.87, +1.94] | +0.03881 [-0.00621, +0.07803] |
| stochastic | DP − Matched CE | +2.40 [-0.28, +4.40] | +0.03488 [+0.01901, +0.05334] |
| stochastic | DP − B0 | +2.46 [-0.24, +4.46] | +0.03480 [+0.01898, +0.05325] |
| stochastic | DP − Original-batch CE | +2.44 [-0.24, +4.45] | +0.03515 [+0.01962, +0.05364] |

## Switches and appliances

| Deployment | Selector | Success | Final Brier |
|---|---|---:|---:|
| greedy | Exact DP | 52.78% | 0.24961 |
| greedy | Matched CE | 51.57% | 0.25190 |
| greedy | Original-batch CE | 52.13% | 0.25345 |
| greedy | B0 | 51.85% | 0.25273 |
| stochastic | Exact DP | 53.08% | 0.24878 |
| stochastic | Matched CE | 51.39% | 0.25235 |
| stochastic | Original-batch CE | 51.34% | 0.25292 |
| stochastic | B0 | 51.38% | 0.25182 |

| Deployment | Contrast | Success, points [95%] | Brier change [95%] |
|---|---|---:|---:|
| greedy | DP − Matched CE | +1.20 [-0.37, +3.61] | -0.00229 [-0.00760, +0.00250] |
| greedy | DP − B0 | +0.93 [+0.00, +2.41] | -0.00312 [-0.00560, -0.00100] |
| greedy | DP − Original-batch CE | +0.65 [-0.65, +2.22] | -0.00384 [-0.01062, +0.00008] |
| stochastic | DP − Matched CE | +1.69 [+0.50, +2.88] | -0.00357 [-0.01117, +0.00376] |
| stochastic | DP − B0 | +1.70 [+0.58, +2.81] | -0.00304 [-0.01064, +0.00409] |
| stochastic | DP − Original-batch CE | +1.74 [+0.53, +2.94] | -0.00414 [-0.01304, +0.00362] |

Intervals use all 3,125 ordered paired resamples of five development rooms, averaging three fitted seeds within room. These comparisons are exploratory and unadjusted. [Room and seed scores](stochastic.json)
