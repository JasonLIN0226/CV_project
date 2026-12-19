# Comparing query weights and sampling density

Three fixed seeds on five development kitchens per task. Higher greedy success and lower Brier loss are better. The primary density contrast is exact mixed feedback minus one sampled query. The reference for weighting is the terminal deployment query. Paired intervals resample five rooms, keeping seeds and requests together. [Prespecified analysis](../roadmap_20261212/feedback.md) · [Paired results and seeds](summary.json)

Every arm uses 360 updates and 291,780,403,200 selector linear MACs per seed. Each frozen world model supplied 1,008 RGB scores in 21 batches for the two splits and a shared training table of 504,576 query and memory pairs. No additional world model or simulator calls occur during fitting. Query counts are distinct clocks receiving nonzero weight per history per update. Fit time excludes diagnostics and table construction.

## Cabinets and drawers

| Training | Success | Final Brier | Early Brier | Site kept | Queries per history | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| Terminal / deployed | 59.68% | 0.29544 | 0.28444 | 63.06% | 1.00 | 20.2 |
| Uniform | 61.53% | 0.28606 | 0.28354 | 63.19% | 9.00 | 13.3 |
| Shuffle + restoration | 60.93% | 0.28567 | 0.28281 | 63.80% | 2.00 | 11.2 |
| Mixed, exact | 60.28% | 0.29164 | 0.28418 | 63.66% | 9.00 | 11.9 |
| Mixed, 1 draw | 60.19% | 0.29283 | 0.28530 | 62.82% | 1.00 | 6.4 |
| Mixed, 4 draws | 60.83% | 0.28751 | 0.28281 | 63.89% | 2.75 | 9.9 |
| Mixed, 16 draws | 60.88% | 0.29151 | 0.28320 | 63.98% | 6.15 | 11.0 |

| First minus second | Success, points [95%] | Final Brier [95%] | Early Brier [95%] |
|---|---:|---:|---:|
| Mixed, exact − Mixed, 1 draw | +0.09 [-1.02, +1.62] | -0.00119 [-0.01187, +0.00979] | -0.00112 [-0.00208, +0.00003] |
| Mixed, exact − Mixed, 4 draws | -0.56 [-1.11, +0.23] | +0.00414 [-0.00249, +0.01023] | +0.00137 [-0.00144, +0.00423] |
| Mixed, exact − Mixed, 16 draws | -0.60 [-1.30, +0.09] | +0.00013 [-0.00368, +0.00395] | +0.00098 [-0.00108, +0.00350] |
| Mixed, 4 draws − Mixed, 1 draw | +0.65 [-0.69, +2.36] | -0.00533 [-0.01976, +0.00589] | -0.00249 [-0.00602, +0.00067] |
| Mixed, 16 draws − Mixed, 1 draw | +0.69 [-0.74, +2.59] | -0.00132 [-0.01410, +0.01265] | -0.00210 [-0.00505, +0.00093] |
| Uniform − Terminal / deployed | +1.85 [-1.11, +5.65] | -0.00938 [-0.02624, +0.00748] | -0.00090 [-0.00792, +0.00447] |
| Shuffle + restoration − Terminal / deployed | +1.25 [-0.28, +2.45] | -0.00977 [-0.02587, +0.00343] | -0.00163 [-0.01114, +0.00788] |
| Mixed, exact − Terminal / deployed | +0.60 [-1.81, +2.92] | -0.00380 [-0.02305, +0.01879] | -0.00026 [-0.00748, +0.00412] |

Expected mixed Brier under each stochastic selector at fixed training epochs, lower is better.

| Mixed target | 0 | 1 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed, 1 draw | 0.27316 | 0.27320 | 0.28000 | 0.28083 | 0.28245 | 0.28390 | 0.28492 | 0.28645 |
| Mixed, 4 draws | 0.27316 | 0.27320 | 0.28055 | 0.28162 | 0.28341 | 0.28585 | 0.28308 | 0.28361 |
| Mixed, 16 draws | 0.27316 | 0.27321 | 0.28048 | 0.28169 | 0.28389 | 0.28545 | 0.28381 | 0.28477 |
| Mixed, exact | 0.27316 | 0.27321 | 0.28056 | 0.28184 | 0.28398 | 0.28620 | 0.28476 | 0.28522 |

Gradient variance from sampling query times on a shared batch. Each entry gives the exact trace and the empirical squared error from 32 replicates.

| Epoch | Squared full gradient | 1 draw | 4 draws | 16 draws | All |
|---|---:|---:|---:|---:|---:|
| 0 | 3.32e-07 | 6.28e-08 / 5.81e-08 | 1.57e-08 / 1.58e-08 | 3.93e-09 / 4.16e-09 | 0 / 0 |
| 10 | 6.64e-05 | 0.000349 / 0.000356 | 8.73e-05 / 9.28e-05 | 2.18e-05 / 2.47e-05 | 0 / 0 |
| 30 | 0.00644 | 0.00827 / 0.00792 | 0.00207 / 0.0024 | 0.000517 / 0.000598 | 0 / 0 |

Maximum discrepancy from archived terminal and mixed controls across all indicators and forecast scores was 0.

## Switches and appliances

| Training | Success | Final Brier | Early Brier | Site kept | Queries per history | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| Terminal / deployed | 52.78% | 0.24571 | 0.25502 | 35.19% | 1.00 | 23.1 |
| Uniform | 52.59% | 0.24572 | 0.25444 | 34.72% | 9.00 | 17.9 |
| Shuffle + restoration | 52.78% | 0.24867 | 0.25568 | 35.37% | 2.00 | 16.9 |
| Mixed, exact | 52.78% | 0.24561 | 0.25486 | 35.19% | 9.00 | 17.6 |
| Mixed, 1 draw | 52.78% | 0.24398 | 0.25470 | 34.44% | 1.00 | 11.5 |
| Mixed, 4 draws | 52.78% | 0.24511 | 0.25467 | 35.00% | 2.75 | 16.7 |
| Mixed, 16 draws | 52.69% | 0.24571 | 0.25487 | 35.09% | 6.15 | 17.5 |

| First minus second | Success, points [95%] | Final Brier [95%] | Early Brier [95%] |
|---|---:|---:|---:|
| Mixed, exact − Mixed, 1 draw | +0.00 [+0.00, +0.00] | +0.00163 [+0.00001, +0.00444] | +0.00016 [-0.00026, +0.00049] |
| Mixed, exact − Mixed, 4 draws | +0.00 [+0.00, +0.00] | +0.00050 [+0.00000, +0.00107] | +0.00019 [-0.00002, +0.00041] |
| Mixed, exact − Mixed, 16 draws | +0.09 [+0.00, +0.28] | -0.00010 [-0.00028, +0.00000] | -0.00001 [-0.00035, +0.00029] |
| Mixed, 4 draws − Mixed, 1 draw | +0.00 [+0.00, +0.00] | +0.00113 [-0.00085, +0.00423] | -0.00003 [-0.00055, +0.00036] |
| Mixed, 16 draws − Mixed, 1 draw | -0.09 [-0.28, +0.00] | +0.00173 [+0.00009, +0.00446] | +0.00017 [+0.00003, +0.00034] |
| Uniform − Terminal / deployed | -0.19 [-0.56, +0.00] | +0.00001 [-0.00391, +0.00304] | -0.00058 [-0.00219, +0.00054] |
| Shuffle + restoration − Terminal / deployed | +0.00 [+0.00, +0.00] | +0.00296 [-0.00151, +0.01010] | +0.00066 [-0.00048, +0.00230] |
| Mixed, exact − Terminal / deployed | +0.00 [+0.00, +0.00] | -0.00010 [-0.00113, +0.00086] | -0.00016 [-0.00028, -0.00006] |

Expected mixed Brier under each stochastic selector at fixed training epochs, lower is better.

| Mixed target | 0 | 1 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed, 1 draw | 0.25538 | 0.25527 | 0.25133 | 0.25186 | 0.25146 | 0.25143 | 0.25142 | 0.25011 |
| Mixed, 4 draws | 0.25538 | 0.25527 | 0.25126 | 0.25153 | 0.25108 | 0.25112 | 0.25087 | 0.25017 |
| Mixed, 16 draws | 0.25538 | 0.25527 | 0.25125 | 0.25157 | 0.25108 | 0.25117 | 0.25081 | 0.25016 |
| Mixed, exact | 0.25538 | 0.25527 | 0.25124 | 0.25156 | 0.25110 | 0.25109 | 0.25069 | 0.25013 |

Gradient variance from sampling query times on a shared batch. Each entry gives the exact trace and the empirical squared error from 32 replicates.

| Epoch | Squared full gradient | 1 draw | 4 draws | 16 draws | All |
|---|---:|---:|---:|---:|---:|
| 0 | 4.93e-07 | 2.34e-08 / 2.71e-08 | 5.84e-09 / 5.66e-09 | 1.46e-09 / 1.71e-09 | 0 / 0 |
| 10 | 4.83e-06 | 1.16e-05 / 9.34e-06 | 2.9e-06 / 2.25e-06 | 7.26e-07 / 6.09e-07 | 0 / 0 |
| 30 | 8.72e-06 | 7.29e-05 / 4.99e-05 | 1.82e-05 / 1.51e-05 | 4.55e-06 / 4.13e-06 | 0 / 0 |

Maximum discrepancy from archived terminal and mixed controls across all indicators and forecast scores was 0.
