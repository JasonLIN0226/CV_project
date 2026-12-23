# Sampled backward actor-critic on the three video tasks

Each fit uses the [FetchSlide configuration](../kernel/selection.json) and a frozen world model. The [development selection](selection.json) chose **relative** under the [refinement protocol](protocol.md). The [original transfer](../transfer/results.md) remains the primary comparison. The refinement is exploratory. The weights are trained separately. See [modified FetchSlide](physical/results.md) for robot outcomes.

Each difference subtracts the comparator from the actor on the same evaluation examples. We average siblings and fixed seeds within each independent scene or family and resample these units jointly 20,000 times with seed 190920. Rates are percentages and their changes are percentage points. Only pointwise 95% intervals that exclude zero support an advantage or disadvantage. These splits have been inspected previously. Intervals omit selection, seed uncertainty and multiplicity.

The main measure is greedy MSE. Cued turn also reports route accuracy. PushT weights the last query and the mean of earlier queries equally. Stochastic loss averages 16 sampled paths. The two Gate test lengths share the same fitted checkpoints. Validation uses different scenes.

Comparisons hold evaluation examples fixed. Training costs, initializations and features can differ. Synthetic memory uses learned tokens and full-prefix methods access extra history. A separately trained empty archive changes the predictor. Privileged references can use annotations or realized outcomes. Supervised start in PushT means terminal supervision unless mixed is specified.

## At a glance

The best observed learned frame selector is selected separately for each row from the listed learned policies, including earlier methods from this project. Its interval is descriptive. The detailed tables also include simple rules, compression and extra-history controls.

| Task | Metric | Actor | Best learned selector | Score | Actor minus selector [95% CI] |
|---|---|---:|---|---:|---:|
| Cued turn, 25 frames | Greedy loss | 0.114923 | Local deletion labels | 0.100091 | +0.014832 [+0.009587, +0.019736] |
| Cued turn, 25 frames | Route accuracy | 71.22 | Local deletion labels | 88.80 | -17.58 [-23.05, -11.85] |
| Cued turn, 41 frames | Greedy loss | 0.123885 | Local deletion labels | 0.101116 | +0.022769 [+0.018798, +0.026656] |
| Cued turn, 41 frames | Route accuracy | 62.63 | Local deletion labels | 94.53 | -31.90 [-35.68, -28.12] |
| Motion after occlusion | Greedy loss | 0.010897 | Terminal, reservoir continuation | 0.006387 | +0.004510 [+0.003961, +0.005077] |
| PushT, clean | Greedy loss | 0.406937 | Cached sampled gradient, mixed start | 0.391243 | +0.015694 [+0.011360, +0.020602] |
| PushT, distractors | Greedy loss | 0.520613 | Exact gradient, mixed start | 0.518316 | +0.002296 [+0.001774, +0.002823] |

## Cued turn, 25 eligible frames

64 independent units and 128 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.114923 [0.110153, 0.119703] | 0.115861 | 0.110533 | 0.118375 |
| Stochastic loss | 0.123047 [0.119068, 0.127213] | 0.123344 | 0.121232 | 0.124565 |
| Route accuracy | 71.22 [66.02, 76.43] | 69.92 | 78.91 | 64.84 |
| Route +3 | 71.35 [66.15, 76.56] | 69.53 | 79.69 | 64.84 |
| Route +6 | 71.09 [65.89, 76.30] | 70.31 | 78.12 | 64.84 |
| Cue retained | 47.92 [38.28, 57.56] | 45.31 | 65.62 | 32.81 |
| MSE +3 | 0.115455 [0.110211, 0.120716] | 0.116994 | 0.110133 | 0.119238 |
| MSE +6 | 0.114391 [0.109893, 0.118935] | 0.114729 | 0.110933 | 0.117511 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (184 combinations), route accuracy 93.75.
- Cue missed (200 combinations), route accuracy 50.50.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.111123 | +0.003800 [-0.001287, +0.008760] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.111733 | +0.003190 [-0.001787, +0.008015] | inconclusive |
| Previous policy | Direct transfer | 0.120763 | -0.005840 [-0.009805, -0.001882] | better |
| Frame selector | Local deletion labels | 0.100091 | +0.014832 [+0.009587, +0.019736] | worse |
| Frame selector | Future similarity | 0.121769 | -0.006846 [-0.011316, -0.002246] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 0.099229 | +0.015694 [+0.011714, +0.019599] | worse |
| Full-prefix access | Full history | 0.102847 | +0.012076 [+0.007586, +0.016379] | worse |
| Input control | Recent frames only | 0.121996 | -0.007073 [-0.011050, -0.002977] | better |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 88.54 | -17.32 [-22.53, -12.11] | worse |
| Previous policy | Tuned sampled gradient | 87.37 | -16.15 [-21.48, -10.68] | worse |
| Previous policy | Direct transfer | 59.64 | +11.59 [+6.90, +16.54] | better |
| Frame selector | Local deletion labels | 88.80 | -17.58 [-23.05, -11.85] | worse |
| Frame selector | Future similarity | 54.69 | +16.54 [+11.20, +22.01] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 83.18 | -11.95 [-17.15, -6.61] | worse |
| Full-prefix access | Full history | 88.93 | -17.71 [-23.18, -12.24] | worse |
| Input control | Recent frames only | 50.00 | +21.22 [+16.02, +26.43] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 98.18 | -50.26 [-59.64, -40.62] | worse |
| Previous policy | Tuned sampled gradient | 96.88 | -48.96 [-58.59, -39.32] | worse |
| Previous policy | Direct transfer | 19.01 | +28.91 [+20.31, +38.02] | better |
| Frame selector | Local deletion labels | 100.00 | -52.08 [-61.72, -42.44] | worse |
| Frame selector | Future similarity | 10.94 | +36.98 [+27.08, +47.14] | better |

## Cued turn, 41 eligible frames

64 independent units and 128 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.123885 [0.119558, 0.128092] | 0.128370 | 0.113943 | 0.129340 |
| Stochastic loss | 0.129957 [0.126308, 0.133665] | 0.129834 | 0.128852 | 0.131184 |
| Route accuracy | 62.63 [59.24, 66.15] | 55.47 | 78.91 | 53.52 |
| Route +3 | 62.50 [59.11, 65.89] | 55.47 | 78.91 | 53.12 |
| Route +6 | 62.76 [59.38, 66.15] | 55.47 | 78.91 | 53.91 |
| Cue retained | 27.86 [22.14, 34.11] | 12.50 | 64.06 | 7.03 |
| MSE +3 | 0.123222 [0.118929, 0.127358] | 0.127880 | 0.112937 | 0.128848 |
| MSE +6 | 0.124548 [0.119681, 0.129411] | 0.128861 | 0.114950 | 0.129833 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (107 combinations), route accuracy 94.86.
- Cue missed (277 combinations), route accuracy 50.18.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.119248 | +0.004636 [-0.002392, +0.011321] | inconclusive |
| Previous policy | Original sampled gradient | 0.122347 | +0.001538 [-0.006534, +0.008726] | inconclusive |
| Previous policy | Direct transfer | 0.131075 | -0.007191 [-0.009991, -0.004341] | better |
| Frame selector | Local deletion labels | 0.101116 | +0.022769 [+0.018798, +0.026656] | worse |
| Frame selector | Future similarity | 0.129087 | -0.005202 [-0.008463, -0.002050] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 0.102054 | +0.021831 [+0.018796, +0.024771] | worse |
| Full-prefix access | Full history | 0.101709 | +0.022176 [+0.018707, +0.025577] | worse |
| Input control | Recent frames only | 0.127428 | -0.003543 [-0.006276, -0.000870] | better |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 87.11 | -24.48 [-28.39, -20.70] | worse |
| Previous policy | Tuned sampled gradient | 86.98 | -24.35 [-28.91, -19.79] | worse |
| Previous policy | Direct transfer | 51.43 | +11.20 [+7.81, +14.45] | better |
| Frame selector | Local deletion labels | 94.53 | -31.90 [-35.68, -28.12] | worse |
| Frame selector | Future similarity | 52.47 | +10.16 [+6.12, +14.19] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 86.20 | -23.57 [-26.80, -20.27] | worse |
| Full-prefix access | Full history | 93.36 | -30.73 [-34.51, -26.82] | worse |
| Input control | Recent frames only | 50.00 | +12.63 [+9.24, +16.15] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 93.49 | -65.62 [-72.40, -58.59] | worse |
| Previous policy | Tuned sampled gradient | 90.89 | -63.02 [-70.31, -55.21] | worse |
| Previous policy | Direct transfer | 3.65 | +24.22 [+18.75, +29.69] | better |
| Frame selector | Local deletion labels | 100.00 | -72.14 [-77.86, -65.89] | worse |
| Frame selector | Future similarity | 4.95 | +22.92 [+15.89, +29.95] | better |

## Motion after occlusion

512 independent units and 1024 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.010897 [0.010261, 0.011561] | 0.010275 | 0.010086 | 0.012330 |
| Stochastic loss | 0.027288 [0.026185, 0.028393] | 0.027384 | 0.027279 | 0.027203 |
| Both cues retained | 30.34 [27.60, 33.17] | 35.35 | 43.26 | 12.40 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (932 combinations), greedy loss 0.006976.
- Cue missed (2,140 combinations), greedy loss 0.012604.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.006394 | +0.004502 [+0.003951, +0.005073] | worse |
| Previous policy | Tuned sampled gradient | 0.006395 | +0.004502 [+0.003949, +0.005072] | worse |
| Previous policy | Direct transfer | 0.014986 | -0.004089 [-0.004738, -0.003435] | better |
| Frame selector | Terminal, reservoir continuation | 0.006387 | +0.004510 [+0.003961, +0.005077] | worse |
| Frame selector | Mixed, reservoir continuation | 0.006441 | +0.004456 [+0.003906, +0.005020] | worse |
| Frame selector | Full-forecast imitation | 0.006464 | +0.004433 [+0.003879, +0.005003] | worse |
| Frame selector | Exact policy gradient | 0.006518 | +0.004379 [+0.003811, +0.004961] | worse |
| Frame selector | Mixed, learned continuation | 0.006653 | +0.004244 [+0.003649, +0.004849] | worse |
| Frame selector | PaFu-KV, matched training scenes | 0.010796 | +0.000101 [-0.000546, +0.000746] | inconclusive |
| Rule | Salience threshold | 0.006378 | +0.004518 [+0.003969, +0.005086] | worse |
| Rule | Attention | 0.010799 | +0.000098 [-0.000647, +0.000846] | inconclusive |
| Full-prefix access | Full history | 0.006238 | +0.004659 [+0.004098, +0.005225] | worse |
| Privileged reference | Hindsight pair | 0.002668 | +0.008229 [+0.007694, +0.008793] | worse |
| Privileged reference | Annotated cue pair | 0.006388 | +0.004508 [+0.003959, +0.005076] | worse |

### Both cues retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 98.96 | -68.62 [-71.48, -65.69] | worse |
| Previous policy | Tuned sampled gradient | 98.83 | -68.49 [-71.35, -65.56] | worse |
| Previous policy | Direct transfer | 17.06 | +13.28 [+9.96, +16.50] | better |
| Frame selector | Mixed, reservoir continuation | 99.25 | -68.91 [-71.74, -66.05] | worse |
| Frame selector | Terminal, reservoir continuation | 99.15 | -68.82 [-71.68, -65.92] | worse |
| Frame selector | Exact policy gradient | 96.13 | -65.79 [-68.82, -62.70] | worse |
| Frame selector | Mixed, learned continuation | 94.66 | -64.32 [-67.55, -61.07] | worse |
| Frame selector | Full-forecast imitation | 94.60 | -64.26 [-67.42, -61.04] | worse |
| Frame selector | PaFu-KV, matched training scenes | 25.42 | +4.92 [+1.60, +8.24] | better |

## PushT, clean

32 independent units and 96 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.406937 [0.384733, 0.431182] | 0.400861 | 0.413728 | 0.406221 |
| Stochastic loss | 0.406811 [0.384604, 0.430844] | 0.401146 | 0.413089 | 0.406197 |
| Final MSE | 0.640241 [0.598539, 0.685186] | 0.628317 | 0.653187 | 0.639220 |
| Earlier MSE | 0.173632 [0.165849, 0.182336] | 0.173405 | 0.174268 | 0.173223 |
| Final MSE +6 | 0.433627 [0.382053, 0.492612] | 0.425917 | 0.443515 | 0.431449 |
| Final MSE +12 | 0.846856 [0.777949, 0.921499] | 0.830718 | 0.862858 | 0.846991 |

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.397582 | +0.009355 [+0.005667, +0.013318] | worse |
| Previous policy | Tuned sampled gradient | 0.397646 | +0.009291 [+0.005881, +0.012985] | worse |
| Previous policy | Direct transfer | 0.406076 | +0.000861 [-0.001200, +0.003502] | inconclusive |
| Frame selector | Cached sampled gradient, mixed start | 0.391243 | +0.015694 [+0.011360, +0.020602] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.391547 | +0.015389 [+0.011336, +0.020161] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.391853 | +0.015083 [+0.011296, +0.019326] | worse |
| Frame selector | Exact gradient, supervised start | 0.392753 | +0.014184 [+0.009974, +0.019126] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.392931 | +0.014006 [+0.009946, +0.018656] | worse |
| Frame selector | Full-forecast imitation, random start | 0.393040 | +0.013897 [+0.009823, +0.018375] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.393232 | +0.013705 [+0.010304, +0.017276] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.393316 | +0.013620 [+0.009813, +0.017739] | worse |
| Frame selector | Exact gradient, mixed start | 0.393534 | +0.013402 [+0.009661, +0.017437] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.393618 | +0.013319 [+0.010014, +0.016840] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.393797 | +0.013140 [+0.009920, +0.016580] | worse |
| Frame selector | Cached sampled gradient, random start | 0.395850 | +0.011086 [+0.007770, +0.014716] | worse |
| Frame selector | Supervision only, mixed start | 0.395969 | +0.010967 [+0.007846, +0.014500] | worse |
| Frame selector | Continued supervision, mixed start | 0.397163 | +0.009774 [+0.006691, +0.013139] | worse |
| Frame selector | Supervision only, terminal start | 0.397312 | +0.009624 [+0.006699, +0.012894] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.397796 | +0.009140 [+0.005368, +0.013331] | worse |
| Frame selector | Exact gradient, random start | 0.398104 | +0.008833 [+0.005536, +0.012652] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.398215 | +0.008722 [+0.005860, +0.011868] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.398225 | +0.008711 [+0.005865, +0.011985] | worse |
| Frame selector | Continued supervision | 0.398448 | +0.008489 [+0.005626, +0.011639] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.398580 | +0.008357 [+0.005298, +0.011711] | worse |
| Frame selector | Auxiliary attention | 0.405397 | +0.001540 [-0.000974, +0.004057] | inconclusive |
| Frame selector | PaFu-KV rescoring | 0.405584 | +0.001352 [-0.001435, +0.004369] | inconclusive |
| Frame selector | SPACE, last command | 0.405794 | +0.001143 [-0.000488, +0.003014] | inconclusive |
| Frame selector | SPACE, short | 0.405949 | +0.000988 [-0.000570, +0.002729] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.406016 | +0.000920 [-0.000637, +0.002671] | inconclusive |
| Frame selector | SPACE, code settings | 0.406045 | +0.000892 [-0.000723, +0.002772] | inconclusive |
| Frame selector | Auxiliary attention, all queries | 0.406860 | +0.000077 [-0.002615, +0.002944] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.407126 | -0.000189 [-0.000933, +0.000582] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.407330 | -0.000394 [-0.001262, +0.000548] | inconclusive |
| Frame selector | PaFu-KV write once, all queries | 0.407559 | -0.000622 [-0.003469, +0.002451] | inconclusive |
| Frame selector | PaFu-KV rescoring, all queries | 0.407559 | -0.000622 [-0.003356, +0.002338] | inconclusive |
| Frame selector | PaFu-KV write once | 0.407578 | -0.000641 [-0.003486, +0.002428] | inconclusive |
| Rule | Visual diversity | 0.396505 | +0.010432 [+0.006798, +0.014436] | worse |
| Rule | Maximum distance | 0.396820 | +0.010116 [+0.006981, +0.013527] | worse |
| Rule | SPACE reservoir control | 0.405949 | +0.000988 [-0.000570, +0.002729] | inconclusive |
| Rule | Prediction surprise | 0.406351 | +0.000586 [-0.001211, +0.002707] | inconclusive |
| Rule | FIFO | 0.406490 | +0.000446 [-0.000309, +0.001305] | inconclusive |
| Rule | Uniform reservoir | 0.406633 | +0.000304 [-0.000537, +0.001071] | inconclusive |
| Rule | WEAVER sparse | 0.406667 | +0.000270 [-0.000477, +0.001065] | inconclusive |
| Rule | Temporal buckets | 0.408232 | -0.001295 [-0.002627, -0.000148] | better |
| Rule | First and last | 0.408232 | -0.001295 [-0.002627, -0.000148] | better |
| Rule | First two | 0.408606 | -0.001669 [-0.003556, -0.000073] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.399868 | +0.007068 [+0.004732, +0.009675] | worse |
| Full-prefix access | Full history | 0.328649 | +0.078288 [+0.056864, +0.099927] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.335418 | +0.071518 [+0.052582, +0.090844] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.407460 | -0.000524 [-0.001582, +0.000473] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.407922 | -0.000985 [-0.002083, -0.000010] | better |
| Input control | Separately trained empty archive | 0.396262 | +0.010675 [+0.008220, +0.013430] | worse |
| Input control | Masked archive | 0.404921 | +0.002016 [+0.000104, +0.004123] | worse |
| Input control | Recent frames only | 0.413148 | -0.006211 [-0.009378, -0.002845] | better |
| Privileged reference | Hindsight pair | 0.376618 | +0.030319 [+0.025040, +0.036011] | worse |
| Privileged reference | Hindsight path | 0.377444 | +0.029492 [+0.024252, +0.035128] | worse |

### Earlier MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.173645 | -0.000014 [-0.000351, +0.000362] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.173673 | -0.000041 [-0.000405, +0.000353] | inconclusive |
| Previous policy | Direct transfer | 0.173692 | -0.000060 [-0.000210, +0.000095] | inconclusive |
| Frame selector | Exact gradient, supervised start | 0.173134 | +0.000498 [+0.000121, +0.000911] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.173201 | +0.000431 [+0.000094, +0.000799] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.173202 | +0.000430 [+0.000104, +0.000796] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.173211 | +0.000421 [+0.000100, +0.000784] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.173230 | +0.000402 [+0.000073, +0.000767] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.173231 | +0.000401 [+0.000045, +0.000798] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.173273 | +0.000359 [+0.000015, +0.000735] | worse |
| Frame selector | Supervision only, mixed start | 0.173292 | +0.000340 [+0.000054, +0.000683] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.173318 | +0.000314 [-0.000022, +0.000685] | inconclusive |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.173328 | +0.000304 [-0.000026, +0.000691] | inconclusive |
| Frame selector | Full-forecast imitation, random start | 0.173342 | +0.000290 [-0.000056, +0.000671] | inconclusive |
| Frame selector | Exact gradient, mixed start | 0.173364 | +0.000268 [-0.000023, +0.000580] | inconclusive |
| Frame selector | Supervision only, terminal start | 0.173369 | +0.000263 [+0.000039, +0.000509] | worse |
| Frame selector | Continued supervision | 0.173384 | +0.000248 [+0.000007, +0.000515] | worse |
| Frame selector | Continued supervision, mixed start | 0.173406 | +0.000226 [-0.000050, +0.000565] | inconclusive |
| Frame selector | Continued supervision, terminal start, final loss | 0.173416 | +0.000216 [-0.000009, +0.000464] | inconclusive |
| Frame selector | Continued supervision, mixed start, final loss | 0.173425 | +0.000206 [-0.000052, +0.000531] | inconclusive |
| Frame selector | Cached sampled gradient, random start | 0.173477 | +0.000154 [-0.000197, +0.000544] | inconclusive |
| Frame selector | SPACE, last command | 0.173557 | +0.000075 [-0.000062, +0.000226] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.173604 | +0.000028 [-0.000107, +0.000170] | inconclusive |
| Frame selector | SPACE, code settings | 0.173605 | +0.000027 [-0.000110, +0.000174] | inconclusive |
| Frame selector | SPACE, short | 0.173605 | +0.000027 [-0.000110, +0.000172] | inconclusive |
| Frame selector | Exact gradient, random start | 0.173640 | -0.000008 [-0.000361, +0.000386] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.173648 | -0.000016 [-0.000120, +0.000092] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.173652 | -0.000020 [-0.000113, +0.000068] | inconclusive |
| Frame selector | Exact gradient, random start, final loss | 0.173718 | -0.000086 [-0.000385, +0.000232] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.173747 | -0.000115 [-0.000459, +0.000286] | inconclusive |
| Frame selector | Auxiliary attention | 0.174602 | -0.000970 [-0.001236, -0.000690] | better |
| Frame selector | PaFu-KV rescoring | 0.174739 | -0.001107 [-0.001440, -0.000749] | better |
| Frame selector | Auxiliary attention, all queries | 0.174935 | -0.001304 [-0.001676, -0.000887] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.175011 | -0.001379 [-0.001754, -0.000958] | better |
| Frame selector | PaFu-KV write once, all queries | 0.175034 | -0.001402 [-0.001786, -0.000966] | better |
| Frame selector | PaFu-KV write once | 0.175035 | -0.001403 [-0.001783, -0.000969] | better |
| Rule | Prediction surprise | 0.173554 | +0.000078 [-0.000086, +0.000290] | inconclusive |
| Rule | Visual diversity | 0.173600 | +0.000032 [-0.000299, +0.000412] | inconclusive |
| Rule | SPACE reservoir control | 0.173605 | +0.000027 [-0.000110, +0.000172] | inconclusive |
| Rule | Maximum distance | 0.173638 | -0.000006 [-0.000322, +0.000358] | inconclusive |
| Rule | WEAVER sparse | 0.173647 | -0.000015 [-0.000113, +0.000076] | inconclusive |
| Rule | FIFO | 0.173704 | -0.000072 [-0.000161, +0.000017] | inconclusive |
| Rule | Uniform reservoir | 0.173711 | -0.000079 [-0.000166, +0.000007] | inconclusive |
| Rule | First and last | 0.173723 | -0.000091 [-0.000363, +0.000092] | inconclusive |
| Rule | Temporal buckets | 0.173723 | -0.000091 [-0.000363, +0.000092] | inconclusive |
| Rule | First two | 0.173793 | -0.000162 [-0.000441, +0.000046] | inconclusive |
| Synthetic memory | Compress to Remember, recurrent | 0.172925 | +0.000707 [+0.000420, +0.001007] | worse |
| Full-prefix access | Full history | 0.167716 | +0.005916 [+0.003771, +0.008074] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.168852 | +0.004780 [+0.002994, +0.006613] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.173675 | -0.000043 [-0.000147, +0.000054] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.173724 | -0.000092 [-0.000189, +0.000002] | inconclusive |
| Input control | Separately trained empty archive | 0.171443 | +0.002189 [+0.001492, +0.002866] | worse |
| Input control | Masked archive | 0.173499 | +0.000133 [-0.000121, +0.000432] | inconclusive |
| Input control | Recent frames only | 0.178443 | -0.004811 [-0.005534, -0.004083] | better |
| Privileged reference | Hindsight pair | 0.170586 | +0.003046 [+0.002576, +0.003564] | worse |
| Privileged reference | Hindsight path | 0.172218 | +0.001413 [+0.001026, +0.001837] | worse |

### Final MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.621518 | +0.018723 [+0.011529, +0.026464] | worse |
| Previous policy | Tuned sampled gradient | 0.621619 | +0.018623 [+0.011974, +0.025835] | worse |
| Previous policy | Direct transfer | 0.638460 | +0.001781 [-0.002303, +0.007128] | inconclusive |
| Frame selector | Cached sampled gradient, mixed start | 0.609274 | +0.030967 [+0.022488, +0.040633] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.609865 | +0.030376 [+0.022486, +0.039703] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.610505 | +0.029736 [+0.022327, +0.037980] | worse |
| Frame selector | Exact gradient, supervised start | 0.612371 | +0.027871 [+0.019675, +0.037441] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.612659 | +0.027583 [+0.019663, +0.036660] | worse |
| Frame selector | Full-forecast imitation, random start | 0.612737 | +0.027504 [+0.019521, +0.036282] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.613191 | +0.027051 [+0.020425, +0.034058] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.613402 | +0.026840 [+0.019447, +0.034880] | worse |
| Frame selector | Exact gradient, mixed start | 0.613705 | +0.026536 [+0.019226, +0.034384] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.613917 | +0.026324 [+0.019881, +0.033187] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.614265 | +0.025976 [+0.019694, +0.032678] | worse |
| Frame selector | Cached sampled gradient, random start | 0.618223 | +0.022018 [+0.015552, +0.029128] | worse |
| Frame selector | Supervision only, mixed start | 0.618647 | +0.021595 [+0.015524, +0.028471] | worse |
| Frame selector | Continued supervision, mixed start | 0.620920 | +0.019322 [+0.013319, +0.025909] | worse |
| Frame selector | Supervision only, terminal start | 0.621255 | +0.018986 [+0.013232, +0.025401] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.621846 | +0.018396 [+0.011011, +0.026581] | worse |
| Frame selector | Exact gradient, random start | 0.622568 | +0.017674 [+0.011300, +0.025180] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.622733 | +0.017509 [+0.011903, +0.023936] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.623004 | +0.017237 [+0.011636, +0.023373] | worse |
| Frame selector | Continued supervision | 0.623512 | +0.016729 [+0.011150, +0.022902] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.623744 | +0.016498 [+0.010528, +0.023034] | worse |
| Frame selector | Auxiliary attention | 0.636191 | +0.004050 [-0.000880, +0.008980] | inconclusive |
| Frame selector | PaFu-KV rescoring | 0.636430 | +0.003811 [-0.001676, +0.009782] | inconclusive |
| Frame selector | SPACE, last command | 0.638031 | +0.002210 [-0.000954, +0.005828] | inconclusive |
| Frame selector | SPACE, short | 0.638292 | +0.001949 [-0.001096, +0.005330] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.638429 | +0.001812 [-0.001224, +0.005210] | inconclusive |
| Frame selector | SPACE, code settings | 0.638484 | +0.001757 [-0.001391, +0.005407] | inconclusive |
| Frame selector | Auxiliary attention, all queries | 0.638785 | +0.001457 [-0.003741, +0.007037] | inconclusive |
| Frame selector | PaFu-KV write once, all queries | 0.640084 | +0.000157 [-0.005328, +0.006117] | inconclusive |
| Frame selector | PaFu-KV rescoring, all queries | 0.640107 | +0.000134 [-0.005141, +0.005895] | inconclusive |
| Frame selector | PaFu-KV write once | 0.640122 | +0.000120 [-0.005377, +0.006075] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.640599 | -0.000358 [-0.001850, +0.001181] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.641013 | -0.000771 [-0.002467, +0.001068] | inconclusive |
| Rule | Visual diversity | 0.619409 | +0.020832 [+0.013743, +0.028697] | worse |
| Rule | Maximum distance | 0.620003 | +0.020238 [+0.014130, +0.026915] | worse |
| Rule | SPACE reservoir control | 0.638292 | +0.001949 [-0.001096, +0.005330] | inconclusive |
| Rule | Prediction surprise | 0.639148 | +0.001094 [-0.002397, +0.005211] | inconclusive |
| Rule | FIFO | 0.639276 | +0.000965 [-0.000489, +0.002630] | inconclusive |
| Rule | Uniform reservoir | 0.639555 | +0.000687 [-0.000974, +0.002172] | inconclusive |
| Rule | WEAVER sparse | 0.639687 | +0.000554 [-0.000886, +0.002095] | inconclusive |
| Rule | Temporal buckets | 0.642740 | -0.002499 [-0.005048, -0.000299] | better |
| Rule | First and last | 0.642740 | -0.002499 [-0.005048, -0.000299] | better |
| Rule | First two | 0.643418 | -0.003177 [-0.006810, -0.000083] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.626811 | +0.013430 [+0.008803, +0.018576] | worse |
| Full-prefix access | Full history | 0.489582 | +0.150659 [+0.109416, +0.192251] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.501984 | +0.138257 [+0.101852, +0.175506] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.641245 | -0.001004 [-0.003120, +0.000974] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.642119 | -0.001878 [-0.004029, +0.000037] | inconclusive |
| Input control | Separately trained empty archive | 0.621081 | +0.019161 [+0.014351, +0.024518] | worse |
| Input control | Masked archive | 0.636342 | +0.003899 [+0.000193, +0.007981] | worse |
| Input control | Recent frames only | 0.647853 | -0.007612 [-0.013863, -0.000904] | better |
| Privileged reference | Hindsight pair | 0.582649 | +0.057592 [+0.047353, +0.068631] | worse |
| Privileged reference | Hindsight path | 0.582670 | +0.057571 [+0.047339, +0.068605] | worse |

## PushT, distractors

32 independent units and 96 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.520613 [0.496656, 0.546154] | 0.522441 | 0.519303 | 0.520094 |
| Stochastic loss | 0.522038 [0.498063, 0.547508] | 0.525222 | 0.520174 | 0.520718 |
| Final MSE | 0.567608 [0.528727, 0.608745] | 0.568974 | 0.565856 | 0.567994 |
| Earlier MSE | 0.473618 [0.458198, 0.490297] | 0.475909 | 0.472750 | 0.472195 |
| Final MSE +6 | 0.394254 [0.345346, 0.451702] | 0.395513 | 0.393157 | 0.394093 |
| Final MSE +12 | 0.740962 [0.678053, 0.807198] | 0.742435 | 0.738555 | 0.741895 |

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.519109 | +0.001504 [+0.001083, +0.001942] | worse |
| Previous policy | Original sampled gradient | 0.519241 | +0.001372 [+0.000932, +0.001846] | worse |
| Previous policy | Direct transfer | 0.521762 | -0.001149 [-0.001621, -0.000707] | better |
| Frame selector | Exact gradient, mixed start | 0.518316 | +0.002296 [+0.001774, +0.002823] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.518436 | +0.002177 [+0.001657, +0.002716] | worse |
| Frame selector | Supervision only, mixed start | 0.518436 | +0.002177 [+0.001624, +0.002764] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.518464 | +0.002149 [+0.001594, +0.002715] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.518488 | +0.002125 [+0.001550, +0.002806] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.518551 | +0.002062 [+0.001538, +0.002610] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.518666 | +0.001947 [+0.001488, +0.002455] | worse |
| Frame selector | Exact gradient, supervised start | 0.518682 | +0.001931 [+0.001433, +0.002476] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.518773 | +0.001840 [+0.001329, +0.002382] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.518790 | +0.001823 [+0.001352, +0.002326] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.518791 | +0.001822 [+0.001336, +0.002315] | worse |
| Frame selector | Continued supervision | 0.518921 | +0.001692 [+0.001260, +0.002131] | worse |
| Frame selector | Continued supervision, mixed start | 0.518933 | +0.001680 [+0.001190, +0.002196] | worse |
| Frame selector | Full-forecast imitation, random start | 0.519009 | +0.001604 [+0.001052, +0.002251] | worse |
| Frame selector | Cached sampled gradient, random start | 0.519030 | +0.001583 [+0.001010, +0.002220] | worse |
| Frame selector | Exact gradient, random start | 0.519067 | +0.001546 [+0.001052, +0.002091] | worse |
| Frame selector | Supervision only, terminal start | 0.519227 | +0.001385 [+0.000933, +0.001887] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.519289 | +0.001324 [+0.000837, +0.001856] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.519558 | +0.001055 [+0.000596, +0.001553] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.519651 | +0.000962 [+0.000523, +0.001410] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.519715 | +0.000898 [+0.000416, +0.001386] | worse |
| Frame selector | SPACE, code settings | 0.521296 | -0.000683 [-0.001085, -0.000292] | better |
| Frame selector | SPACE, short | 0.521304 | -0.000691 [-0.001091, -0.000302] | better |
| Frame selector | SPACE, reservoir continuation | 0.521305 | -0.000692 [-0.001092, -0.000303] | better |
| Frame selector | SPACE, last command | 0.521328 | -0.000715 [-0.001112, -0.000326] | better |
| Frame selector | Auxiliary attention, all queries | 0.522001 | -0.001388 [-0.001938, -0.000898] | better |
| Frame selector | FrameMorrow online, I-JEPA | 0.522004 | -0.001391 [-0.001968, -0.000821] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.522131 | -0.001518 [-0.002115, -0.000983] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.522178 | -0.001565 [-0.002190, -0.000974] | better |
| Frame selector | PaFu-KV rescoring | 0.522664 | -0.002051 [-0.002632, -0.001511] | better |
| Frame selector | Auxiliary attention | 0.522687 | -0.002074 [-0.002639, -0.001553] | better |
| Frame selector | PaFu-KV write once | 0.522925 | -0.002312 [-0.002906, -0.001746] | better |
| Frame selector | PaFu-KV write once, all queries | 0.522959 | -0.002346 [-0.002939, -0.001788] | better |
| Rule | First two | 0.519966 | +0.000647 [+0.000007, +0.001393] | worse |
| Rule | Maximum distance | 0.520752 | -0.000139 [-0.000557, +0.000285] | inconclusive |
| Rule | First and last | 0.520754 | -0.000141 [-0.000687, +0.000492] | inconclusive |
| Rule | Temporal buckets | 0.520754 | -0.000141 [-0.000687, +0.000492] | inconclusive |
| Rule | Visual diversity | 0.521125 | -0.000512 [-0.000899, -0.000119] | better |
| Rule | Prediction surprise | 0.521247 | -0.000635 [-0.001067, -0.000208] | better |
| Rule | SPACE reservoir control | 0.521304 | -0.000691 [-0.001091, -0.000302] | better |
| Rule | Uniform reservoir | 0.521360 | -0.000747 [-0.001140, -0.000387] | better |
| Rule | FIFO | 0.522056 | -0.001443 [-0.001953, -0.001012] | better |
| Rule | WEAVER sparse | 0.522092 | -0.001480 [-0.001969, -0.001018] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.507508 | +0.013105 [+0.011417, +0.014960] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.504959 | +0.015654 [+0.013905, +0.017639] | worse |
| Full-prefix access | Full history | 0.505776 | +0.014837 [+0.013028, +0.016931] | worse |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.521652 | -0.001039 [-0.001637, -0.000454] | better |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.521723 | -0.001110 [-0.001559, -0.000666] | better |
| Input control | Separately trained empty archive | 0.510343 | +0.010270 [+0.008577, +0.012156] | worse |
| Input control | Masked archive | 0.515598 | +0.005015 [+0.003988, +0.006066] | worse |
| Input control | Recent frames only | 0.536695 | -0.016082 [-0.018559, -0.013603] | better |
| Privileged reference | Hindsight pair | 0.512702 | +0.007911 [+0.007310, +0.008559] | worse |
| Privileged reference | Hindsight path | 0.514819 | +0.005794 [+0.005227, +0.006419] | worse |

### Earlier MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.471970 | +0.001648 [+0.001177, +0.002159] | worse |
| Previous policy | Tuned sampled gradient | 0.472091 | +0.001527 [+0.001101, +0.001978] | worse |
| Previous policy | Direct transfer | 0.474986 | -0.001369 [-0.001848, -0.000917] | better |
| Frame selector | Exact gradient, mixed start | 0.471271 | +0.002347 [+0.001777, +0.002942] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.471284 | +0.002333 [+0.001769, +0.002932] | worse |
| Frame selector | Supervision only, mixed start | 0.471312 | +0.002305 [+0.001711, +0.002922] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.471376 | +0.002241 [+0.001668, +0.002845] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.471461 | +0.002157 [+0.001569, +0.002791] | worse |
| Frame selector | Exact gradient, supervised start | 0.471586 | +0.002032 [+0.001438, +0.002722] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.471627 | +0.001990 [+0.001447, +0.002601] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.471644 | +0.001974 [+0.001376, +0.002670] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.471826 | +0.001791 [+0.001222, +0.002405] | worse |
| Frame selector | Continued supervision | 0.471857 | +0.001761 [+0.001292, +0.002282] | worse |
| Frame selector | Continued supervision, mixed start | 0.471917 | +0.001700 [+0.001242, +0.002200] | worse |
| Frame selector | Cached sampled gradient, random start | 0.471944 | +0.001674 [+0.001113, +0.002341] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.472013 | +0.001605 [+0.001093, +0.002167] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.472017 | +0.001601 [+0.001061, +0.002193] | worse |
| Frame selector | Full-forecast imitation, random start | 0.472037 | +0.001581 [+0.001039, +0.002255] | worse |
| Frame selector | Exact gradient, random start | 0.472062 | +0.001555 [+0.001045, +0.002104] | worse |
| Frame selector | Supervision only, terminal start | 0.472444 | +0.001173 [+0.000700, +0.001685] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.472553 | +0.001065 [+0.000584, +0.001581] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.472620 | +0.000997 [+0.000529, +0.001511] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.472841 | +0.000777 [+0.000291, +0.001287] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.472867 | +0.000751 [+0.000256, +0.001287] | worse |
| Frame selector | SPACE, short | 0.474506 | -0.000888 [-0.001232, -0.000553] | better |
| Frame selector | SPACE, reservoir continuation | 0.474508 | -0.000890 [-0.001235, -0.000556] | better |
| Frame selector | SPACE, code settings | 0.474509 | -0.000891 [-0.001234, -0.000558] | better |
| Frame selector | SPACE, last command | 0.474533 | -0.000915 [-0.001261, -0.000578] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.474844 | -0.001226 [-0.001728, -0.000759] | better |
| Frame selector | Auxiliary attention, all queries | 0.475066 | -0.001448 [-0.001963, -0.000977] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.475082 | -0.001465 [-0.002057, -0.000887] | better |
| Frame selector | FrameMorrow online, I-JEPA | 0.475135 | -0.001517 [-0.002051, -0.000976] | better |
| Frame selector | Auxiliary attention | 0.475790 | -0.002173 [-0.002748, -0.001623] | better |
| Frame selector | PaFu-KV rescoring | 0.475830 | -0.002212 [-0.002839, -0.001615] | better |
| Frame selector | PaFu-KV write once, all queries | 0.475951 | -0.002334 [-0.002986, -0.001713] | better |
| Frame selector | PaFu-KV write once | 0.476000 | -0.002382 [-0.003093, -0.001713] | better |
| Rule | First two | 0.473407 | +0.000211 [-0.000580, +0.001087] | inconclusive |
| Rule | Maximum distance | 0.473904 | -0.000286 [-0.000803, +0.000231] | inconclusive |
| Rule | Temporal buckets | 0.474073 | -0.000456 [-0.001148, +0.000293] | inconclusive |
| Rule | First and last | 0.474073 | -0.000456 [-0.001148, +0.000293] | inconclusive |
| Rule | Prediction surprise | 0.474193 | -0.000575 [-0.000993, -0.000149] | better |
| Rule | Visual diversity | 0.474322 | -0.000704 [-0.001243, -0.000168] | better |
| Rule | Uniform reservoir | 0.474424 | -0.000806 [-0.001182, -0.000440] | better |
| Rule | SPACE reservoir control | 0.474506 | -0.000888 [-0.001232, -0.000553] | better |
| Rule | FIFO | 0.475141 | -0.001523 [-0.001970, -0.001106] | better |
| Rule | WEAVER sparse | 0.475208 | -0.001590 [-0.002096, -0.001113] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.454665 | +0.018953 [+0.016251, +0.021842] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.450984 | +0.022633 [+0.019884, +0.025607] | worse |
| Full-prefix access | Full history | 0.453282 | +0.020336 [+0.017325, +0.023524] | worse |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.474723 | -0.001105 [-0.001589, -0.000615] | better |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.474901 | -0.001283 [-0.001799, -0.000762] | better |
| Input control | Separately trained empty archive | 0.462168 | +0.011449 [+0.008984, +0.014006] | worse |
| Input control | Masked archive | 0.468113 | +0.005505 [+0.003941, +0.007084] | worse |
| Input control | Recent frames only | 0.491201 | -0.017583 [-0.020058, -0.015069] | better |
| Privileged reference | Hindsight pair | 0.465050 | +0.008567 [+0.007841, +0.009325] | worse |
| Privileged reference | Hindsight path | 0.468638 | +0.004980 [+0.004303, +0.005701] | worse |

### Final MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.566126 | +0.001482 [+0.000887, +0.002112] | worse |
| Previous policy | Original sampled gradient | 0.566512 | +0.001096 [+0.000499, +0.001742] | worse |
| Previous policy | Direct transfer | 0.568538 | -0.000930 [-0.001548, -0.000327] | better |
| Frame selector | Exact gradient, mixed start, final loss | 0.565332 | +0.002276 [+0.001628, +0.003003] | worse |
| Frame selector | Exact gradient, mixed start | 0.565362 | +0.002246 [+0.001600, +0.002877] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.565551 | +0.002057 [+0.001332, +0.002796] | worse |
| Frame selector | Supervision only, mixed start | 0.565560 | +0.002048 [+0.001363, +0.002767] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.565563 | +0.002046 [+0.001434, +0.002661] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.565570 | +0.002038 [+0.001410, +0.002647] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.565588 | +0.002020 [+0.001373, +0.002681] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.565641 | +0.001967 [+0.001308, +0.002650] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.565704 | +0.001904 [+0.001366, +0.002460] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.565719 | +0.001889 [+0.001286, +0.002507] | worse |
| Frame selector | Exact gradient, supervised start | 0.565778 | +0.001830 [+0.001241, +0.002410] | worse |
| Frame selector | Continued supervision, mixed start | 0.565949 | +0.001659 [+0.001000, +0.002326] | worse |
| Frame selector | Full-forecast imitation, random start | 0.565982 | +0.001627 [+0.000920, +0.002389] | worse |
| Frame selector | Continued supervision | 0.565986 | +0.001622 [+0.001065, +0.002190] | worse |
| Frame selector | Supervision only, terminal start | 0.566011 | +0.001597 [+0.000951, +0.002253] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.566025 | +0.001583 [+0.000898, +0.002325] | worse |
| Frame selector | Exact gradient, random start | 0.566071 | +0.001537 [+0.000877, +0.002232] | worse |
| Frame selector | Cached sampled gradient, random start | 0.566116 | +0.001492 [+0.000775, +0.002247] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.566434 | +0.001174 [+0.000625, +0.001726] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.566495 | +0.001113 [+0.000510, +0.001733] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.566589 | +0.001019 [+0.000377, +0.001654] | worse |
| Frame selector | SPACE, code settings | 0.568082 | -0.000474 [-0.001098, +0.000143] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.568102 | -0.000494 [-0.001113, +0.000125] | inconclusive |
| Frame selector | SPACE, short | 0.568102 | -0.000494 [-0.001112, +0.000123] | inconclusive |
| Frame selector | SPACE, last command | 0.568124 | -0.000516 [-0.001126, +0.000087] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.568874 | -0.001266 [-0.002018, -0.000528] | better |
| Frame selector | Auxiliary attention, all queries | 0.568935 | -0.001327 [-0.002033, -0.000691] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.569274 | -0.001666 [-0.002452, -0.000926] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.569417 | -0.001809 [-0.002596, -0.001075] | better |
| Frame selector | PaFu-KV rescoring | 0.569497 | -0.001889 [-0.002640, -0.001164] | better |
| Frame selector | Auxiliary attention | 0.569583 | -0.001975 [-0.002746, -0.001274] | better |
| Frame selector | PaFu-KV write once | 0.569849 | -0.002241 [-0.002962, -0.001547] | better |
| Frame selector | PaFu-KV write once, all queries | 0.569966 | -0.002358 [-0.003089, -0.001670] | better |
| Rule | First two | 0.566526 | +0.001082 [+0.000301, +0.001937] | worse |
| Rule | First and last | 0.567435 | +0.000173 [-0.000421, +0.000833] | inconclusive |
| Rule | Temporal buckets | 0.567435 | +0.000173 [-0.000421, +0.000833] | inconclusive |
| Rule | Maximum distance | 0.567601 | +0.000008 [-0.000499, +0.000532] | inconclusive |
| Rule | Visual diversity | 0.567927 | -0.000319 [-0.000727, +0.000074] | inconclusive |
| Rule | SPACE reservoir control | 0.568102 | -0.000494 [-0.001112, +0.000123] | inconclusive |
| Rule | Uniform reservoir | 0.568295 | -0.000687 [-0.001219, -0.000171] | better |
| Rule | Prediction surprise | 0.568302 | -0.000694 [-0.001296, -0.000100] | better |
| Rule | FIFO | 0.568971 | -0.001363 [-0.002071, -0.000738] | better |
| Rule | WEAVER sparse | 0.568977 | -0.001369 [-0.001991, -0.000727] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.560351 | +0.007257 [+0.005411, +0.009127] | worse |
| Full-prefix access | Full history | 0.558270 | +0.009338 [+0.007190, +0.011472] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.558934 | +0.008674 [+0.006697, +0.010693] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.568544 | -0.000936 [-0.001512, -0.000349] | better |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.568582 | -0.000974 [-0.001804, -0.000160] | better |
| Input control | Separately trained empty archive | 0.558518 | +0.009090 [+0.007003, +0.011250] | worse |
| Input control | Masked archive | 0.563083 | +0.004525 [+0.003112, +0.005939] | worse |
| Input control | Recent frames only | 0.582189 | -0.014581 [-0.018824, -0.010316] | better |
| Privileged reference | Hindsight pair | 0.560353 | +0.007255 [+0.006506, +0.008085] | worse |
| Privileged reference | Hindsight path | 0.561001 | +0.006607 [+0.005812, +0.007486] | worse |

## Cued turn, preliminary validation, 25 eligible frames

96 independent units and 192 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.115923 [0.112175, 0.119709] | 0.117984 | 0.112670 | 0.117117 |
| Stochastic loss | 0.122958 [0.119493, 0.126438] | 0.123723 | 0.120669 | 0.124483 |
| Route accuracy | 73.26 [69.10, 77.52] | 69.79 | 77.34 | 72.66 |
| Route +3 | 73.09 [68.92, 77.26] | 69.79 | 77.60 | 71.88 |
| Route +6 | 73.44 [69.10, 77.78] | 69.79 | 77.08 | 73.44 |
| Cue retained | 50.17 [42.19, 58.51] | 40.62 | 64.58 | 45.31 |
| MSE +3 | 0.116074 [0.112387, 0.119764] | 0.118270 | 0.112633 | 0.117319 |
| MSE +6 | 0.115773 [0.111705, 0.119906] | 0.117697 | 0.112706 | 0.116914 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (289 combinations), route accuracy 94.81.
- Cue missed (287 combinations), route accuracy 51.57.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.110874 | +0.005049 [+0.000891, +0.008925] | worse |
| Previous policy | Original sampled gradient | 0.112579 | +0.003345 [-0.000841, +0.007326] | inconclusive |
| Previous policy | Direct transfer | 0.121545 | -0.005621 [-0.008679, -0.002599] | better |
| Frame selector | Local deletion labels | 0.099337 | +0.016587 [+0.012472, +0.020389] | worse |
| Frame selector | Future similarity | 0.123316 | -0.007393 [-0.010659, -0.004110] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 0.098337 | +0.017586 [+0.014369, +0.020715] | worse |
| Full-prefix access | Full history | 0.102940 | +0.012984 [+0.009626, +0.016096] | worse |
| Input control | Recent frames only | 0.124967 | -0.009043 [-0.012112, -0.005985] | better |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 90.80 | -17.53 [-21.96, -13.02] | worse |
| Previous policy | Original sampled gradient | 90.36 | -17.10 [-21.53, -12.59] | worse |
| Previous policy | Direct transfer | 62.07 | +11.20 [+7.55, +15.02] | better |
| Frame selector | Local deletion labels | 94.53 | -21.27 [-25.52, -16.93] | worse |
| Frame selector | Future similarity | 56.08 | +17.19 [+12.50, +21.87] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 87.33 | -14.06 [-18.31, -9.66] | worse |
| Full-prefix access | Full history | 93.84 | -20.57 [-24.83, -16.15] | worse |
| Input control | Recent frames only | 50.00 | +23.26 [+19.10, +27.52] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 97.57 | -47.40 [-55.56, -39.06] | worse |
| Previous policy | Original sampled gradient | 96.70 | -46.53 [-54.69, -38.19] | worse |
| Previous policy | Direct transfer | 24.83 | +25.35 [+18.58, +32.29] | better |
| Frame selector | Local deletion labels | 100.00 | -49.83 [-57.81, -41.49] | worse |
| Frame selector | Future similarity | 13.72 | +36.46 [+26.91, +46.01] | better |

## Modified FetchSlide

Greedy success was **70.87 [68.57, 73.02]%**. Each of the three new actors and the three direct fits reproduced every retained pair, command, role indicator and outcome from the probe stream on 8,192 inventories. This check reuses recorded outcomes. The paired 95% intervals resample 64 physical setups, preserving the 128 inventories per setup and three fits.

| Comparator | Success (%) | Actor minus comparator (pp) [95% CI] | Result |
|---|---:|---:|---|
| Direct transfer | 72.68 | -1.81 [-2.73, -0.87] | worse |
| Tuned sampled gradient | 45.26 | +25.61 [+23.28, +27.92] | better |
| Neural imitation, supervised start | 61.50 | +9.37 [+7.78, +10.86] | better |
| Fitted future regret | 73.73 | -2.86 [-3.85, -1.89] | worse |
| Arrival model | 75.32 | -4.45 [-5.42, -3.45] | worse |
| Peak rule | 76.12 | -5.26 [-6.92, -3.63] | worse |
| Full history | 92.79 | -21.92 [-23.51, -20.28] | worse |

## Training work

Gate holdout reuses the validation weights. Requests count visited memories at scored queries. Forecasts merge identical requests within a pass. The motion adapter uses three frozen world models per memory. The tuned sampled gradient uses 30 passes and the same 16 paths per pass. The ratio divides actor forecasts by tuned forecasts. These counts exclude development runs. Elapsed fit time excludes data loading and evaluation. Hardware and throughput differ.

| Task | Seed | Decisions | Requests | Forecasts | Tuned forecasts | Ratio | Seconds | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Motion after occlusion | 17 | 1,001,280 | 49,152 | 43,798 | 54,828 | 79.9% | 39.3 | 2386.9 |
| Motion after occlusion | 29 | 1,001,280 | 49,152 | 43,977 | 57,265 | 76.8% | 39.9 | 2394.4 |
| Motion after occlusion | 43 | 1,001,280 | 49,152 | 43,959 | 55,520 | 79.2% | 39.8 | 2398.7 |
| PushT, clean | 17 | 6,642,864 | 6,642,864 | 5,579,472 | 12,188,043 | 45.8% | 166.1 | 1424.2 |
| PushT, clean | 29 | 6,642,864 | 6,642,864 | 5,577,479 | 14,562,836 | 38.3% | 182.9 | 1405.6 |
| PushT, clean | 43 | 6,642,864 | 6,642,864 | 5,575,091 | 14,407,439 | 38.7% | 489.9 | 1402.3 |
| PushT, distractors | 17 | 6,642,864 | 6,642,864 | 5,579,121 | 5,937,052 | 94.0% | 163.2 | 1373.3 |
| PushT, distractors | 29 | 6,642,864 | 6,642,864 | 5,576,655 | 5,966,655 | 93.5% | 157.5 | 1480.1 |
| PushT, distractors | 43 | 6,642,864 | 6,642,864 | 5,574,919 | 5,889,745 | 94.7% | 567.6 | 1434.7 |
| Cued turn, preliminary validation | 17 | 1,130,496 | 49,152 | 43,970 | 53,950 | 81.5% | 19.6 | 2124.8 |
| Cued turn, preliminary validation | 29 | 1,130,496 | 49,152 | 43,844 | 50,129 | 87.5% | 19.7 | 2124.0 |
| Cued turn, preliminary validation | 43 | 1,130,496 | 49,152 | 43,871 | 52,193 | 84.1% | 19.6 | 2125.2 |
| Modified FetchSlide | 17 | 1,548,288 | 110,592 | 80,237 | 117,524 | 68.3% | 23.3 | 942.2 |
| Modified FetchSlide | 29 | 1,548,288 | 110,592 | 80,932 | 117,257 | 69.0% | 25.3 | 943.5 |
| Modified FetchSlide | 43 | 1,548,288 | 110,592 | 80,827 | 128,035 | 63.1% | 27.4 | 941.6 |
