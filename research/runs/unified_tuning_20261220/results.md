# Shared selector after tuning

All post-selection fits use **interact** from the [locked configuration](selection.json) under the [tuning protocol](protocol.md). The comparison holds parameter counts, initialization seeds, decision budgets, data and frozen world models fixed. The pooling function, exploration schedule and learning rate were eligible for tuning. The default clean PushT fit at seed 17 ran on GPU, while the refit runs on CPU. The same seed can produce different samples on different devices.

The intervals condition on the chosen configuration and fitted seeds. They do not account for hyperparameter search or multiple comparisons. Evaluation on previously inspected splits remains exploratory.

## Paired changes from the default configuration

Each difference subtracts the default from the tuned score. Lower loss and higher success or accuracy are preferable. Cue and role retention are diagnostics. Rates use percentages and differences use percentage points.

| Task | Measure | Default | Tuned | Tuned minus default [95% CI] |
|---|---|---:|---:|---:|
| Cued turn, 25 frames | Greedy loss | 0.111123 | 0.111733 | +0.000610 [-0.002361, +0.003346] |
| Cued turn, 25 frames | Stochastic loss | 0.111111 | 0.111541 | +0.000430 [-0.002435, +0.003072] |
| Cued turn, 25 frames | Route accuracy | 88.54 | 87.37 | -1.17 [-3.13, +0.91] |
| Cued turn, 25 frames | Cue retained | 98.18 | 96.88 | -1.30 [-3.91, +1.30] |
| Cued turn, 41 frames | Greedy loss | 0.122347 | 0.119248 | -0.003099 [-0.007241, +0.000744] |
| Cued turn, 41 frames | Stochastic loss | 0.121766 | 0.119313 | -0.002453 [-0.006513, +0.001321] |
| Cued turn, 41 frames | Route accuracy | 87.11 | 86.98 | -0.13 [-2.34, +1.95] |
| Cued turn, 41 frames | Cue retained | 93.49 | 90.89 | -2.60 [-6.25, +0.52] |
| Motion after occlusion | Greedy loss | 0.006394 | 0.006395 | +0.000000 [-0.000003, +0.000004] |
| Motion after occlusion | Stochastic loss | 0.006412 | 0.006426 | +0.000014 [+0.000001, +0.000033] |
| Motion after occlusion | Both cues retained | 98.96 | 98.83 | -0.13 [-0.36, +0.07] |
| PushT, clean | Greedy loss | 0.397582 | 0.397646 | +0.000064 [-0.001683, +0.001802] |
| PushT, clean | Stochastic loss | 0.397407 | 0.397578 | +0.000170 [-0.001509, +0.001846] |
| PushT, clean | Final MSE | 0.621518 | 0.621619 | +0.000101 [-0.003334, +0.003489] |
| PushT, clean | Earlier MSE | 0.173645 | 0.173673 | +0.000027 [-0.000105, +0.000157] |
| PushT, distractors | Greedy loss | 0.519241 | 0.519109 | -0.000132 [-0.000424, +0.000154] |
| PushT, distractors | Stochastic loss | 0.519248 | 0.519110 | -0.000138 [-0.000435, +0.000152] |
| PushT, distractors | Final MSE | 0.566512 | 0.566126 | -0.000385 [-0.000769, -0.000006] |
| PushT, distractors | Earlier MSE | 0.471970 | 0.472091 | +0.000121 [-0.000182, +0.000457] |
| Modified FetchSlide | Greedy success | 42.95 | 45.26 | +2.31 [+1.43, +3.24] |
| Modified FetchSlide | Stochastic success | 42.89 | 45.27 | +2.38 [+1.50, +3.31] |
| Modified FetchSlide | Both roles retained | 70.97 | 97.53 | +26.56 [+25.68, +27.43] |
| Cued turn, preliminary validation, 25 frames | Greedy loss | 0.112579 | 0.110874 | -0.001704 [-0.004160, +0.000578] |
| Cued turn, preliminary validation, 25 frames | Stochastic loss | 0.112372 | 0.110942 | -0.001430 [-0.003752, +0.000730] |
| Cued turn, preliminary validation, 25 frames | Route accuracy | 90.36 | 90.80 | +0.43 [-1.04, +2.00] |
| Cued turn, preliminary validation, 25 frames | Cue retained | 96.70 | 97.57 | +0.87 [-0.69, +2.60] |

## Coverage and matched baseline comparisons

15 of 15 training runs and 15 of 15 primary evaluations verified. Preliminary Gate validation covers 3 of 3 fits. Evaluation of the same weights on both Gate splits counts as one fit. Only complete three-seed panels receive intervals.

We average siblings and fits within each scene, family or physical fixture. Intervals use 20,000 paired bootstrap draws with seed 190920 and are pointwise, conditional on the trained fits. These splits have been inspected before. Rates are percentages and their differences are percentage points.

Greedy deployment takes one path. Stochastic risk averages 16 paths per record. PushT loss gives equal weight to the last query and the mean over earlier queries. FetchSlide loss is failure probability.

The shared policy starts from random weights. Cached sampled gradients use exhaustive pair tables. Full history exceeds the two-slot budget, recurrent compressors synthesize new representations and some competitors use additional features. The comparison uses paired evaluation examples. Training cost varies.

## Cued turn, 25 eligible frames

64 independent units, 128 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.111733 [0.105399, 0.118164] |
| Stochastic loss | 0.111541 [0.105264, 0.117900] |
| Route accuracy | 87.37 [81.51, 92.58] |
| Route +3 | 87.50 [81.51, 92.71] |
| Route +6 | 87.24 [81.25, 92.45] |
| Cue retained | 96.88 [94.00, 99.22] |
| MSE +3 | 0.110846 [0.104182, 0.117607] |
| MSE +6 | 0.112620 [0.106354, 0.119027] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 0.100091 | +0.011643 [+0.007476, +0.016030] | worse |
| Future similarity | 0.121769 | -0.010036 [-0.016214, -0.003637] | better |
| Full history | 0.102847 | +0.008887 [+0.004938, +0.012940] | worse |
| Recent frames only | 0.121996 | -0.010262 [-0.015973, -0.004201] | better |
| Recurrent compression, all 10 starts | 0.099229 | +0.012504 [+0.007907, +0.017206] | worse |

### Route accuracy, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 88.80 | -1.43 [-4.04, +1.43] | inconclusive |
| Future similarity | 54.69 | +32.68 [+26.69, +38.15] | better |
| Full history | 88.93 | -1.56 [-4.56, +1.56] | inconclusive |
| Recent frames only | 50.00 | +37.37 [+31.51, +42.58] | better |
| Recurrent compression, all 10 starts | 83.18 | +4.19 [+1.05, +7.14] | better |

### Cue retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 100.00 | -3.12 [-6.00, -0.78] | worse |
| Future similarity | 10.94 | +85.94 [+79.43, +91.93] | better |

## Cued turn, 41 eligible frames

64 independent units, 128 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.119248 [0.112064, 0.126731] |
| Stochastic loss | 0.119313 [0.112130, 0.126800] |
| Route accuracy | 86.98 [82.68, 91.02] |
| Route +3 | 87.50 [83.07, 91.67] |
| Route +6 | 86.46 [82.29, 90.62] |
| Cue retained | 90.89 [85.16, 95.57] |
| MSE +3 | 0.116961 [0.110371, 0.123717] |
| MSE +6 | 0.121536 [0.113452, 0.130006] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 0.101116 | +0.018133 [+0.012253, +0.024985] | worse |
| Future similarity | 0.129087 | -0.009838 [-0.016403, -0.002583] | better |
| Full history | 0.101709 | +0.017540 [+0.011618, +0.024330] | worse |
| Recent frames only | 0.127428 | -0.008180 [-0.014707, -0.000936] | better |
| Recurrent compression, all 10 starts | 0.102054 | +0.017195 [+0.011093, +0.024062] | worse |

### Route accuracy, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 94.53 | -7.55 [-10.68, -4.56] | worse |
| Future similarity | 52.47 | +34.51 [+29.95, +38.67] | better |
| Full history | 93.36 | -6.38 [-9.64, -3.52] | worse |
| Recent frames only | 50.00 | +36.98 [+32.68, +41.02] | better |
| Recurrent compression, all 10 starts | 86.20 | +0.78 [-2.84, +4.22] | inconclusive |

### Cue retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 100.00 | -9.11 [-14.84, -4.43] | worse |
| Future similarity | 4.95 | +85.94 [+79.43, +91.67] | better |

## Motion after occlusion

512 independent units, 1024 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.006395 [0.005821, 0.006996] |
| Stochastic loss | 0.006426 [0.005849, 0.007026] |
| Both cues retained | 98.83 [97.95, 99.54] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Full history | 0.006238 | +0.000157 [-0.000032, +0.000338] | inconclusive |
| Exact policy gradient | 0.006518 | -0.000123 [-0.000224, -0.000045] | better |
| Full-forecast imitation | 0.006464 | -0.000069 [-0.000131, -0.000021] | better |
| PaFu-KV, matched training scenes | 0.010796 | -0.004401 [-0.004890, -0.003932] | better |

### Both cues retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Exact policy gradient | 96.13 | +2.70 [+1.79, +3.71] | better |
| Full-forecast imitation | 94.60 | +4.23 [+2.57, +6.02] | better |
| PaFu-KV, matched training scenes | 25.42 | +73.40 [+70.48, +76.24] | better |

## PushT, clean

32 independent units, 96 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.397646 [0.376055, 0.421382] |
| Stochastic loss | 0.397578 [0.375939, 0.421330] |
| Final MSE | 0.621619 [0.580848, 0.665870] |
| Earlier MSE | 0.173673 [0.165918, 0.182387] |
| Final MSE +6 | 0.423173 [0.372944, 0.480683] |
| Final MSE +12 | 0.820065 [0.754911, 0.892002] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Full history | 0.328649 | +0.068997 [+0.047963, +0.089316] | worse |
| Masked archive | 0.404921 | -0.007275 [-0.010097, -0.004668] | better |
| Recent frames only | 0.413148 | -0.015502 [-0.018473, -0.012724] | better |
| Separately trained empty archive | 0.396262 | +0.001384 [-0.001511, +0.004105] | inconclusive |
| Uniform reservoir | 0.406633 | -0.008987 [-0.012413, -0.005786] | better |
| FIFO | 0.406490 | -0.008845 [-0.012272, -0.005708] | better |
| Exact gradient, supervised start | 0.392753 | +0.004893 [+0.002496, +0.007519] | worse |
| Full-forecast imitation, supervised start | 0.393316 | +0.004329 [+0.002243, +0.006601] | worse |
| Continued supervision | 0.398448 | -0.000802 [-0.002949, +0.001255] | inconclusive |
| Cached sampled gradient, supervised start | 0.393232 | +0.004414 [+0.002543, +0.006393] | worse |
| Exact gradient, random start | 0.398104 | -0.000458 [-0.002328, +0.001373] | inconclusive |
| Full-forecast imitation, random start | 0.393040 | +0.004606 [+0.002154, +0.006957] | worse |
| Cached sampled gradient, random start | 0.395850 | +0.001795 [+0.000588, +0.003042] | worse |
| PaFu-KV write once | 0.407578 | -0.009932 [-0.012376, -0.007714] | better |
| PaFu-KV rescoring | 0.405584 | -0.007939 [-0.010216, -0.005669] | better |
| PaFu-KV write once, all queries | 0.407559 | -0.009913 [-0.012329, -0.007697] | better |
| PaFu-KV rescoring, all queries | 0.407559 | -0.009913 [-0.012311, -0.007720] | better |
| SPACE, reservoir continuation | 0.406016 | -0.008371 [-0.011381, -0.005543] | better |
| SPACE, last command | 0.405794 | -0.008148 [-0.011076, -0.005277] | better |
| WEAVER sparse | 0.406667 | -0.009021 [-0.012606, -0.005746] | better |
| FrameMorrow online, I-JEPA | 0.407126 | -0.009480 [-0.013350, -0.005981] | better |
| FrameMorrow online, DINOv2 | 0.407330 | -0.009684 [-0.013166, -0.006415] | better |
| FrameMorrow full prefix, I-JEPA | 0.407460 | -0.009815 [-0.013879, -0.006163] | better |
| FrameMorrow full prefix, DINOv2 | 0.407922 | -0.010276 [-0.014146, -0.006729] | better |
| Compress to Remember, full prefix | 0.335418 | +0.062227 [+0.043640, +0.080413] | worse |
| Compress to Remember, recurrent | 0.399868 | -0.002223 [-0.005120, +0.000559] | inconclusive |

## PushT, distractors

32 independent units, 96 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.519109 [0.495370, 0.544406] |
| Stochastic loss | 0.519110 [0.495366, 0.544410] |
| Final MSE | 0.566126 [0.527341, 0.607162] |
| Earlier MSE | 0.472091 [0.456772, 0.488668] |
| Final MSE +6 | 0.393529 [0.344687, 0.451096] |
| Final MSE +12 | 0.738723 [0.675859, 0.805147] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Full history | 0.505776 | +0.013333 [+0.011655, +0.015208] | worse |
| Masked archive | 0.515598 | +0.003511 [+0.002565, +0.004455] | worse |
| Recent frames only | 0.536695 | -0.017586 [-0.020161, -0.015022] | better |
| Separately trained empty archive | 0.510343 | +0.008766 [+0.007074, +0.010536] | worse |
| Uniform reservoir | 0.521360 | -0.002251 [-0.002817, -0.001736] | better |
| FIFO | 0.522056 | -0.002947 [-0.003645, -0.002315] | better |
| Exact gradient, supervised start | 0.518682 | +0.000427 [-0.000043, +0.000887] | inconclusive |
| Full-forecast imitation, supervised start | 0.518551 | +0.000558 [+0.000163, +0.000945] | worse |
| Continued supervision | 0.518921 | +0.000187 [-0.000138, +0.000523] | inconclusive |
| Cached sampled gradient, supervised start | 0.518773 | +0.000336 [-0.000068, +0.000742] | inconclusive |
| Exact gradient, random start | 0.519067 | +0.000042 [-0.000258, +0.000342] | inconclusive |
| Full-forecast imitation, random start | 0.519009 | +0.000100 [-0.000227, +0.000479] | inconclusive |
| Cached sampled gradient, random start | 0.519030 | +0.000078 [-0.000239, +0.000433] | inconclusive |
| PaFu-KV write once | 0.522925 | -0.003816 [-0.004648, -0.003015] | better |
| PaFu-KV rescoring | 0.522664 | -0.003555 [-0.004354, -0.002797] | better |
| PaFu-KV write once, all queries | 0.522959 | -0.003850 [-0.004671, -0.003076] | better |
| PaFu-KV rescoring, all queries | 0.522178 | -0.003070 [-0.003827, -0.002348] | better |
| SPACE, reservoir continuation | 0.521305 | -0.002196 [-0.002714, -0.001727] | better |
| SPACE, last command | 0.521328 | -0.002220 [-0.002755, -0.001735] | better |
| WEAVER sparse | 0.522092 | -0.002984 [-0.003635, -0.002371] | better |
| FrameMorrow online, I-JEPA | 0.522004 | -0.002896 [-0.003666, -0.002162] | better |
| FrameMorrow online, DINOv2 | 0.522131 | -0.003022 [-0.003822, -0.002289] | better |
| FrameMorrow full prefix, I-JEPA | 0.521723 | -0.002614 [-0.003242, -0.002010] | better |
| FrameMorrow full prefix, DINOv2 | 0.521652 | -0.002544 [-0.003277, -0.001851] | better |
| Compress to Remember, full prefix | 0.504959 | +0.014149 [+0.012512, +0.015960] | worse |
| Compress to Remember, recurrent | 0.507508 | +0.011601 [+0.010061, +0.013262] | worse |

## Modified FetchSlide

64 independent units, 8192 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.547404 [0.518229, 0.577230] |
| Stochastic loss | 0.547328 [0.518257, 0.577176] |
| Greedy success | 45.26 [42.28, 48.18] |
| Stochastic success | 45.27 [42.28, 48.17] |
| Both roles retained | 97.53 [97.22, 97.81] |

### Greedy success, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Fitted future regret | 73.73 | -28.47 [-30.99, -25.96] | worse |
| Fitted fixed survivors | 50.34 | -5.08 [-8.62, -1.60] | worse |
| Fitted KL regret | 72.94 | -27.68 [-30.11, -25.17] | worse |
| Neural imitation, supervised start | 61.50 | -16.24 [-18.13, -14.32] | worse |
| Exact regret, supervised start | 58.86 | -13.60 [-15.11, -12.08] | worse |
| Exact regret, random start | 48.28 | -3.02 [-4.37, -1.64] | worse |
| Neural imitation, random start | 47.92 | -2.66 [-4.98, -0.35] | worse |
| Supervised initialization | 38.60 | +6.66 [+4.26, +9.08] | better |
| Cached sampled regret, supervised start, K=4 | 56.37 | -11.11 [-12.45, -9.74] | worse |
| Cached sampled regret, supervised start, K=40 | 58.11 | -12.85 [-14.64, -11.09] | worse |
| Cached sampled regret, random start, K=4 | 48.31 | -3.05 [-4.18, -1.90] | worse |
| Cached sampled regret, random start, K=40 | 48.24 | -2.98 [-4.19, -1.77] | worse |
| Two-byte GRU | 10.88 | +34.38 [+31.37, +37.32] | better |
| Coverage rule | 72.11 | -26.85 [-30.83, -22.88] | worse |
| Peak rule | 76.12 | -30.86 [-33.94, -27.71] | worse |
| Arrival model | 75.32 | -30.06 [-32.44, -27.58] | worse |
| FIFO | 11.10 | +34.16 [+31.24, +36.98] | better |
| Reservoir | 13.75 | +31.51 [+28.55, +34.48] | better |
| Recent only | 7.84 | +37.42 [+34.28, +40.49] | better |
| Full history | 92.79 | -47.53 [-50.65, -44.27] | worse |

## Cued turn, preliminary validation, 25 eligible frames

This separate validation split contains the original 96 paired scenes. It provides no paired comparison with the held-out scenes.

96 independent units, 192 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.110874 [0.106426, 0.115666] |
| Stochastic loss | 0.110942 [0.106517, 0.115704] |
| Route accuracy | 90.80 [87.50, 93.75] |
| Route +3 | 90.80 [87.50, 93.75] |
| Route +6 | 90.80 [87.50, 93.75] |
| Cue retained | 97.57 [95.66, 99.13] |
| MSE +3 | 0.109952 [0.105786, 0.114375] |
| MSE +6 | 0.111797 [0.106888, 0.117125] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 0.099337 | +0.011538 [+0.008125, +0.015200] | worse |
| Future similarity | 0.123316 | -0.012442 [-0.017078, -0.007408] | better |
| Full history | 0.102940 | +0.007935 [+0.005175, +0.010862] | worse |
| Recent frames only | 0.124967 | -0.014092 [-0.018084, -0.009764] | better |
| Recurrent compression, all 10 starts | 0.098337 | +0.012537 [+0.008894, +0.016430] | worse |

### Route accuracy, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 94.53 | -3.73 [-6.25, -1.39] | worse |
| Future similarity | 56.08 | +34.72 [+30.56, +38.72] | better |
| Full history | 93.84 | -3.04 [-5.21, -0.95] | worse |
| Recent frames only | 50.00 | +40.80 [+37.50, +43.75] | better |
| Recurrent compression, all 10 starts | 87.33 | +3.47 [+0.51, +6.28] | better |

### Cue retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 100.00 | -2.43 [-4.34, -0.87] | worse |
| Future similarity | 13.72 | +83.85 [+77.60, +89.41] | better |

## Training cost per fit

Counts exclude data preparation, frozen model fitting, feature extraction and collecting physical outcomes. Sharing merges identical memory requests within a minibatch. These counts do not measure throughput.

| Task | Seed | Device | Decisions | Requests | After sharing | Seconds | Peak MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| Motion after occlusion | 17 | cpu | 10,012,800 | 491,520 | 54,828 | 239.3 | — |
| Motion after occlusion | 29 | cpu | 10,012,800 | 491,520 | 57,265 | 214.4 | — |
| Motion after occlusion | 43 | cpu | 10,012,800 | 491,520 | 55,520 | 261.8 | — |
| PushT, clean | 17 | cpu | 66,428,640 | 66,428,640 | 12,188,043 | 2373.2 | — |
| PushT, clean | 29 | cpu | 66,428,640 | 66,428,640 | 14,562,836 | 2619.5 | — |
| PushT, clean | 43 | cpu | 66,428,640 | 66,428,640 | 14,407,439 | 2829.9 | — |
| PushT, distractors | 17 | cpu | 66,428,640 | 66,428,640 | 5,937,052 | 4563.4 | — |
| PushT, distractors | 29 | cpu | 66,428,640 | 66,428,640 | 5,966,655 | 4218.8 | — |
| PushT, distractors | 43 | cpu | 66,428,640 | 66,428,640 | 5,889,745 | 4306.7 | — |
| Modified FetchSlide | 17 | cpu | 15,482,880 | 1,105,920 | 117,524 | 127.8 | — |
| Modified FetchSlide | 29 | cpu | 15,482,880 | 1,105,920 | 117,257 | 124.7 | — |
| Modified FetchSlide | 43 | cpu | 15,482,880 | 1,105,920 | 128,035 | 220.9 | — |
| Cued turn, preliminary validation | 17 | cpu | 11,304,960 | 491,520 | 53,950 | 361.1 | — |
| Cued turn, preliminary validation | 29 | cpu | 11,304,960 | 491,520 | 50,129 | 448.4 | — |
| Cued turn, preliminary validation | 43 | cpu | 11,304,960 | 491,520 | 52,193 | 442.5 | — |
