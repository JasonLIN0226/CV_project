# What does history add across the trajectory?

[Design](protocol.md) · [All contrasts, fits and checks](summary.json) · [Trained alternatives](../acquisition_mixed_start_20261213/results.md)

Scores are standardized forecast MSE averaged over +6 and +12. Earlier error weights the eligible queries before the final one equally within each episode. Mixed error averages earlier and final error equally. Lower is better. The reference uses final supervision followed by mixed exact DP. All selectors use two historical slots plus four recent frames.

## Clean

| Method | Earlier | Final | Mixed | Reference − row, mixed [95%] |
|---|---:|---:|---:|---:|
| Recent only | 0.748414 | 0.615466 | 0.681940 | -0.039110 [-0.059702, -0.019303] |
| Trained empty | 0.770915 | 0.615512 | 0.693213 | -0.050383 [-0.070137, -0.031209] |
| Masked slots | 0.795634 | 0.654614 | 0.725124 | -0.082294 [-0.101662, -0.062424] |
| Uniform reservoir | 0.829264 | 0.652191 | 0.740727 | -0.097897 [-0.117737, -0.077877] |
| FIFO | 0.817495 | 0.675443 | 0.746469 | -0.103639 [-0.125464, -0.081345] |
| First two | 0.809099 | 0.681029 | 0.745064 | -0.102234 [-0.125021, -0.079434] |
| First and latest | 0.820544 | 0.680274 | 0.750409 | -0.107579 [-0.129905, -0.084975] |
| Maximum distance | 0.873588 | 0.461111 | 0.667350 | -0.024520 [-0.037749, -0.011684] |
| Full prefix | 0.950615 | 0.430916 | 0.690765 | -0.047935 [-0.063113, -0.033116] |
| Exact DP · final supervision · mixed feedback | 0.802579 | 0.483081 | 0.642830 |  |
| Exact DP · mixed supervision · mixed feedback | 0.800888 | 0.472968 | 0.636928 |  |
| Imitation · final supervision · mixed feedback | 0.866431 | 0.446786 | 0.656608 |  |
| Imitation · mixed supervision · mixed feedback | 0.862770 | 0.447383 | 0.655076 |  |
| Sampled gradient · final supervision · mixed feedback | 0.806447 | 0.483684 | 0.645066 |  |
| Sampled gradient · mixed supervision · mixed feedback | 0.805585 | 0.467420 | 0.636502 |  |

| Policy minus control | Earlier [95%] | Final [95%] | Mixed [95%] |
|---|---:|---:|---:|
| Exact DP · final supervision · mixed feedback − Recent only | +0.054165 [+0.036323, +0.072529] | -0.132385 [-0.167987, -0.097024] | -0.039110 [-0.059702, -0.019303] |
| Exact DP · final supervision · mixed feedback − Trained empty | +0.031664 [+0.014005, +0.049741] | -0.132431 [-0.166661, -0.097865] | -0.050383 [-0.070137, -0.031209] |
| Sampled gradient · final supervision · mixed feedback − Recent only | +0.058033 [+0.039342, +0.077342] | -0.131782 [-0.164021, -0.098639] | -0.036874 [-0.055869, -0.017783] |
| Sampled gradient · final supervision · mixed feedback − Trained empty | +0.035532 [+0.017453, +0.054082] | -0.131828 [-0.163047, -0.099582] | -0.048148 [-0.066558, -0.029398] |
| Imitation · final supervision · mixed feedback − Recent only | +0.118017 [+0.098612, +0.138574] | -0.168680 [-0.200136, -0.135381] | -0.025331 [-0.045052, -0.005461] |
| Imitation · final supervision · mixed feedback − Trained empty | +0.095516 [+0.075779, +0.116185] | -0.168726 [-0.199366, -0.136242] | -0.036605 [-0.056002, -0.016699] |
| Exact DP · mixed supervision · mixed feedback − Recent only | +0.052474 [+0.033072, +0.074214] | -0.142498 [-0.173982, -0.109734] | -0.045012 [-0.063653, -0.025917] |
| Exact DP · mixed supervision · mixed feedback − Trained empty | +0.029973 [+0.011477, +0.050868] | -0.142544 [-0.172814, -0.110757] | -0.056286 [-0.074080, -0.037596] |
| Sampled gradient · mixed supervision · mixed feedback − Recent only | +0.057171 [+0.039420, +0.076691] | -0.148046 [-0.179516, -0.114976] | -0.045437 [-0.063584, -0.026934] |
| Sampled gradient · mixed supervision · mixed feedback − Trained empty | +0.034670 [+0.017710, +0.053367] | -0.148092 [-0.178506, -0.116061] | -0.056711 [-0.074259, -0.038681] |
| Imitation · mixed supervision · mixed feedback − Recent only | +0.114356 [+0.095910, +0.133910] | -0.168083 [-0.198992, -0.134978] | -0.026863 [-0.046125, -0.007360] |
| Imitation · mixed supervision · mixed feedback − Trained empty | +0.091856 [+0.073219, +0.111306] | -0.168129 [-0.198213, -0.135771] | -0.038137 [-0.056845, -0.018748] |

### Accounting for the reference difference

| Difference | Earlier [95%] | Final [95%] | Mixed [95%] |
|---|---:|---:|---:|
| Trained empty − recent only | +0.022501 [+0.019834, +0.025163] | +0.000046 [-0.002825, +0.002767] | +0.011274 [+0.009144, +0.013391] |
| Masked A6 − trained empty | +0.024719 [-0.004354, +0.054680] | +0.039102 [+0.027703, +0.050974] | +0.031911 [+0.019782, +0.044550] |
| Selected − masked A6 | +0.006946 [-0.019756, +0.032717] | -0.171533 [-0.213449, -0.130747] | -0.082294 [-0.101662, -0.062424] |
| Selected − recent only | +0.054165 [+0.036323, +0.072529] | -0.132385 [-0.167987, -0.097024] | -0.039110 [-0.059702, -0.019303] |

## Distractors

| Method | Earlier | Final | Mixed | Reference − row, mixed [95%] |
|---|---:|---:|---:|---:|
| Recent only | 0.760506 | 0.561488 | 0.660997 | -0.004768 [-0.017019, +0.008096] |
| Trained empty | 0.774998 | 0.563393 | 0.669195 | -0.012966 [-0.024870, -0.000526] |
| Masked slots | 0.809497 | 0.617372 | 0.713434 | -0.057205 [-0.071683, -0.042849] |
| Uniform reservoir | 0.833410 | 0.624381 | 0.728896 | -0.072666 [-0.087788, -0.057638] |
| FIFO | 0.831555 | 0.643897 | 0.737726 | -0.081497 [-0.098714, -0.064530] |
| First two | 0.829699 | 0.650004 | 0.739852 | -0.083622 [-0.102804, -0.064955] |
| First and latest | 0.832358 | 0.648154 | 0.740256 | -0.084027 [-0.102330, -0.066085] |
| Maximum distance | 0.827134 | 0.560353 | 0.693743 | -0.037514 [-0.055110, -0.019794] |
| Full prefix | 0.911571 | 0.460994 | 0.686282 | -0.030053 [-0.046193, -0.012804] |
| Exact DP · final supervision · mixed feedback | 0.832740 | 0.479719 | 0.656229 |  |
| Exact DP · mixed supervision · mixed feedback | 0.830543 | 0.477243 | 0.653893 |  |
| Imitation · final supervision · mixed feedback | 0.838660 | 0.471460 | 0.655060 |  |
| Imitation · mixed supervision · mixed feedback | 0.836169 | 0.473848 | 0.655008 |  |
| Sampled gradient · final supervision · mixed feedback | 0.833777 | 0.477622 | 0.655700 |  |
| Sampled gradient · mixed supervision · mixed feedback | 0.830832 | 0.478914 | 0.654873 |  |

| Policy minus control | Earlier [95%] | Final [95%] | Mixed [95%] |
|---|---:|---:|---:|
| Exact DP · final supervision · mixed feedback − Recent only | +0.072234 [+0.060513, +0.085915] | -0.081769 [-0.104982, -0.057557] | -0.004768 [-0.017019, +0.008096] |
| Exact DP · final supervision · mixed feedback − Trained empty | +0.057742 [+0.045904, +0.071185] | -0.083674 [-0.106736, -0.059747] | -0.012966 [-0.024870, -0.000526] |
| Sampled gradient · final supervision · mixed feedback − Recent only | +0.073271 [+0.061458, +0.086795] | -0.083866 [-0.107306, -0.059651] | -0.005297 [-0.018241, +0.007857] |
| Sampled gradient · final supervision · mixed feedback − Trained empty | +0.058779 [+0.047011, +0.072018] | -0.085771 [-0.108821, -0.061702] | -0.013496 [-0.025885, -0.000750] |
| Imitation · final supervision · mixed feedback − Recent only | +0.078153 [+0.064775, +0.092836] | -0.090028 [-0.116847, -0.062846] | -0.005937 [-0.021279, +0.009506] |
| Imitation · final supervision · mixed feedback − Trained empty | +0.063662 [+0.050253, +0.078115] | -0.091933 [-0.118253, -0.065075] | -0.014136 [-0.029315, +0.001266] |
| Exact DP · mixed supervision · mixed feedback − Recent only | +0.070037 [+0.057196, +0.084788] | -0.084246 [-0.109176, -0.058808] | -0.007104 [-0.020027, +0.006417] |
| Exact DP · mixed supervision · mixed feedback − Trained empty | +0.055545 [+0.042832, +0.070030] | -0.086150 [-0.110862, -0.060703] | -0.015303 [-0.027936, -0.002173] |
| Sampled gradient · mixed supervision · mixed feedback − Recent only | +0.070326 [+0.059246, +0.083169] | -0.082574 [-0.109849, -0.055127] | -0.006124 [-0.019601, +0.007628] |
| Sampled gradient · mixed supervision · mixed feedback − Trained empty | +0.055834 [+0.044896, +0.068308] | -0.084479 [-0.111197, -0.057213] | -0.014322 [-0.027418, -0.000933] |
| Imitation · mixed supervision · mixed feedback − Recent only | +0.075662 [+0.064144, +0.088509] | -0.087640 [-0.114982, -0.060409] | -0.005989 [-0.019284, +0.007228] |
| Imitation · mixed supervision · mixed feedback − Trained empty | +0.061171 [+0.049767, +0.073867] | -0.089545 [-0.116424, -0.062688] | -0.014187 [-0.027057, -0.001212] |

### Accounting for the reference difference

| Difference | Earlier [95%] | Final [95%] | Mixed [95%] |
|---|---:|---:|---:|
| Trained empty − recent only | +0.014492 [+0.013027, +0.016010] | +0.001905 [-0.000776, +0.004617] | +0.008198 [+0.006439, +0.010016] |
| Masked A6 − trained empty | +0.034499 [+0.025991, +0.043122] | +0.053979 [+0.040283, +0.069053] | +0.044239 [+0.034968, +0.054201] |
| Selected − masked A6 | +0.023243 [+0.009371, +0.037726] | -0.137653 [-0.164982, -0.110338] | -0.057205 [-0.071683, -0.042849] |
| Selected − recent only | +0.072234 [+0.060513, +0.085915] | -0.081769 [-0.104982, -0.057557] | -0.004768 [-0.017019, +0.008096] |

## Interpretation and checks

The first three mean differences add to the fourth. The intervals are paired separately. Only the selected versus masked contrast in that breakdown holds the A6 weights fixed. Masking all slots may be outside the adapter's training distribution. The breakdown is descriptive.

FIFO, the first two, first and latest, maximum distance, uniform reservoir and learned selectors use the same frozen A6 world model. The reservoir score averages each legal pair's loss exactly. Full prefix receives more history. Recent only omits the adapter. Trained empty has a separately trained adapter that always received masked slots.

The 20,000 common resamples use 32 development families, keeping three siblings and three matched fits together. The intervals condition on those fits and are unadjusted across comparisons. No new physical families or actions entered this analysis. Each replay covered 4,572 queries, checked all nine systems against the archived two queries and verified four rules' retained indices.
