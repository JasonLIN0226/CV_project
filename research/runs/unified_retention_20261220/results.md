# One sampled eviction policy across four tasks

15 of 15 training runs and 15 of 15 primary evaluations verified. Preliminary Gate validation covers 3 of 3 fits. Evaluation of the same weights on both Gate splits counts as one fit. Only complete three-seed panels receive intervals.

We average siblings and fits within each scene, family or physical fixture. Intervals use 20,000 paired bootstrap draws with seed 190920 and are pointwise, conditional on the trained fits. These splits have been inspected before. Rates are percentages and their differences are percentage points.

Greedy deployment takes one path. Stochastic risk averages 16 paths per record. PushT loss gives equal weight to the last query and the mean over earlier queries. FetchSlide loss is failure probability.

The shared policy starts from random weights. Cached sampled gradients use exhaustive pair tables. Full history exceeds the two-slot budget, recurrent compressors synthesize new representations and some competitors use additional features. The comparison uses paired evaluation examples. Training cost varies.

## Cued turn, 25 eligible frames

64 independent units, 128 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.111123 [0.104637, 0.117681] |
| Stochastic loss | 0.111111 [0.104692, 0.117602] |
| Route accuracy | 88.54 [82.68, 93.62] |
| Route +3 | 89.06 [83.07, 94.27] |
| Route +6 | 88.02 [82.03, 93.23] |
| Cue retained | 98.18 [96.09, 99.74] |
| MSE +3 | 0.110316 [0.103730, 0.117009] |
| MSE +6 | 0.111930 [0.105365, 0.118665] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 0.100091 | +0.011032 [+0.006905, +0.015500] | worse |
| Future similarity | 0.121769 | -0.010646 [-0.016801, -0.004299] | better |
| Full history | 0.102847 | +0.008276 [+0.003918, +0.012860] | worse |
| Recent frames only | 0.121996 | -0.010873 [-0.016889, -0.004573] | better |
| Recurrent compression, all 10 starts | 0.099229 | +0.011894 [+0.007086, +0.016943] | worse |

### Route accuracy, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 88.80 | -0.26 [-2.73, +2.34] | inconclusive |
| Future similarity | 54.69 | +33.85 [+27.99, +39.32] | better |
| Full history | 88.93 | -0.39 [-3.26, +2.47] | inconclusive |
| Recent frames only | 50.00 | +38.54 [+32.68, +43.62] | better |
| Recurrent compression, all 10 starts | 83.18 | +5.36 [+2.29, +8.22] | better |

### Cue retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 100.00 | -1.82 [-3.91, -0.26] | worse |
| Future similarity | 10.94 | +87.24 [+81.25, +92.71] | better |

## Cued turn, 41 eligible frames

64 independent units, 128 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.122347 [0.114206, 0.131106] |
| Stochastic loss | 0.121766 [0.113835, 0.130131] |
| Route accuracy | 87.11 [83.07, 90.89] |
| Route +3 | 87.76 [83.59, 91.67] |
| Route +6 | 86.46 [82.29, 90.36] |
| Cue retained | 93.49 [88.28, 97.66] |
| MSE +3 | 0.119367 [0.112000, 0.127203] |
| MSE +6 | 0.125328 [0.116191, 0.135286] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 0.101116 | +0.021231 [+0.014057, +0.029537] | worse |
| Future similarity | 0.129087 | -0.006740 [-0.014536, +0.001908] | inconclusive |
| Full history | 0.101709 | +0.020639 [+0.014069, +0.028463] | worse |
| Recent frames only | 0.127428 | -0.005081 [-0.012687, +0.003514] | inconclusive |
| Recurrent compression, all 10 starts | 0.102054 | +0.020293 [+0.013138, +0.028560] | worse |

### Route accuracy, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 94.53 | -7.42 [-10.42, -4.69] | worse |
| Future similarity | 52.47 | +34.64 [+30.08, +38.93] | better |
| Full history | 93.36 | -6.25 [-9.24, -3.52] | worse |
| Recent frames only | 50.00 | +37.11 [+33.07, +40.89] | better |
| Recurrent compression, all 10 starts | 86.20 | +0.91 [-2.34, +3.97] | inconclusive |

### Cue retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 100.00 | -6.51 [-11.72, -2.34] | worse |
| Future similarity | 4.95 | +88.54 [+82.55, +93.75] | better |

## Motion after occlusion

512 independent units, 1024 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.006394 [0.005821, 0.006996] |
| Stochastic loss | 0.006412 [0.005838, 0.007012] |
| Both cues retained | 98.96 [98.18, 99.61] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Full history | 0.006238 | +0.000156 [-0.000033, +0.000336] | inconclusive |
| Exact policy gradient | 0.006518 | -0.000124 [-0.000225, -0.000046] | better |
| Full-forecast imitation | 0.006464 | -0.000069 [-0.000131, -0.000021] | better |
| PaFu-KV, matched training scenes | 0.010796 | -0.004402 [-0.004891, -0.003934] | better |

### Both cues retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Exact policy gradient | 96.13 | +2.83 [+1.92, +3.84] | better |
| Full-forecast imitation | 94.60 | +4.36 [+2.73, +6.12] | better |
| PaFu-KV, matched training scenes | 25.42 | +73.54 [+70.64, +76.37] | better |

## PushT, clean

32 independent units, 96 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.397582 [0.375825, 0.421738] |
| Stochastic loss | 0.397407 [0.375642, 0.421550] |
| Final MSE | 0.621518 [0.580466, 0.666435] |
| Earlier MSE | 0.173645 [0.165898, 0.182354] |
| Final MSE +6 | 0.423911 [0.372149, 0.484403] |
| Final MSE +12 | 0.819125 [0.755039, 0.889956] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Full history | 0.328649 | +0.068933 [+0.048210, +0.088858] | worse |
| Masked archive | 0.404921 | -0.007339 [-0.010436, -0.004322] | better |
| Recent frames only | 0.413148 | -0.015566 [-0.018406, -0.012795] | better |
| Separately trained empty archive | 0.396262 | +0.001320 [-0.001910, +0.004475] | inconclusive |
| Uniform reservoir | 0.406633 | -0.009051 [-0.012700, -0.005543] | better |
| FIFO | 0.406490 | -0.008909 [-0.012664, -0.005388] | better |
| Exact gradient, supervised start | 0.392753 | +0.004829 [+0.002936, +0.006981] | worse |
| Full-forecast imitation, supervised start | 0.393316 | +0.004265 [+0.002591, +0.006036] | worse |
| Continued supervision | 0.398448 | -0.000866 [-0.003234, +0.001421] | inconclusive |
| Cached sampled gradient, supervised start | 0.393232 | +0.004350 [+0.002014, +0.007127] | worse |
| Exact gradient, random start | 0.398104 | -0.000522 [-0.002771, +0.001784] | inconclusive |
| Full-forecast imitation, random start | 0.393040 | +0.004542 [+0.002220, +0.007092] | worse |
| Cached sampled gradient, random start | 0.395850 | +0.001732 [+0.000191, +0.003419] | worse |
| PaFu-KV write once | 0.407578 | -0.009996 [-0.012832, -0.007262] | better |
| PaFu-KV rescoring | 0.405584 | -0.008003 [-0.010744, -0.005071] | better |
| PaFu-KV write once, all queries | 0.407559 | -0.009977 [-0.012832, -0.007224] | better |
| PaFu-KV rescoring, all queries | 0.407559 | -0.009977 [-0.012775, -0.007235] | better |
| SPACE, reservoir continuation | 0.406016 | -0.008435 [-0.011844, -0.005185] | better |
| SPACE, last command | 0.405794 | -0.008212 [-0.011532, -0.004963] | better |
| WEAVER sparse | 0.406667 | -0.009085 [-0.013003, -0.005444] | better |
| FrameMorrow online, I-JEPA | 0.407126 | -0.009544 [-0.013704, -0.005711] | better |
| FrameMorrow online, DINOv2 | 0.407330 | -0.009748 [-0.013500, -0.006196] | better |
| FrameMorrow full prefix, I-JEPA | 0.407460 | -0.009879 [-0.014217, -0.005884] | better |
| FrameMorrow full prefix, DINOv2 | 0.407922 | -0.010340 [-0.014358, -0.006601] | better |
| Compress to Remember, full prefix | 0.335418 | +0.062163 [+0.044326, +0.079658] | worse |
| Compress to Remember, recurrent | 0.399868 | -0.002286 [-0.005571, +0.000963] | inconclusive |

## PushT, distractors

32 independent units, 96 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.519241 [0.495392, 0.544577] |
| Stochastic loss | 0.519248 [0.495404, 0.544597] |
| Final MSE | 0.566512 [0.527629, 0.607610] |
| Earlier MSE | 0.471970 [0.456506, 0.488639] |
| Final MSE +6 | 0.393814 [0.344961, 0.451135] |
| Final MSE +12 | 0.739210 [0.676438, 0.805636] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Full history | 0.505776 | +0.013465 [+0.011787, +0.015347] | worse |
| Masked archive | 0.515598 | +0.003643 [+0.002714, +0.004549] | worse |
| Recent frames only | 0.536695 | -0.017454 [-0.019879, -0.015004] | better |
| Separately trained empty archive | 0.510343 | +0.008898 [+0.007274, +0.010618] | worse |
| Uniform reservoir | 0.521360 | -0.002119 [-0.002710, -0.001594] | better |
| FIFO | 0.522056 | -0.002815 [-0.003531, -0.002194] | better |
| Exact gradient, supervised start | 0.518682 | +0.000559 [+0.000117, +0.000984] | worse |
| Full-forecast imitation, supervised start | 0.518551 | +0.000690 [+0.000306, +0.001058] | worse |
| Continued supervision | 0.518921 | +0.000319 [+0.000021, +0.000633] | worse |
| Cached sampled gradient, supervised start | 0.518773 | +0.000468 [+0.000066, +0.000861] | worse |
| Exact gradient, random start | 0.519067 | +0.000174 [-0.000123, +0.000491] | inconclusive |
| Full-forecast imitation, random start | 0.519009 | +0.000232 [-0.000107, +0.000616] | inconclusive |
| Cached sampled gradient, random start | 0.519030 | +0.000211 [-0.000163, +0.000635] | inconclusive |
| PaFu-KV write once | 0.522925 | -0.003684 [-0.004509, -0.002918] | better |
| PaFu-KV rescoring | 0.522664 | -0.003423 [-0.004230, -0.002681] | better |
| PaFu-KV write once, all queries | 0.522959 | -0.003718 [-0.004551, -0.002957] | better |
| PaFu-KV rescoring, all queries | 0.522178 | -0.002938 [-0.003738, -0.002200] | better |
| SPACE, reservoir continuation | 0.521305 | -0.002064 [-0.002625, -0.001553] | better |
| SPACE, last command | 0.521328 | -0.002088 [-0.002663, -0.001566] | better |
| WEAVER sparse | 0.522092 | -0.002852 [-0.003525, -0.002228] | better |
| FrameMorrow online, I-JEPA | 0.522004 | -0.002764 [-0.003554, -0.002007] | better |
| FrameMorrow online, DINOv2 | 0.522131 | -0.002890 [-0.003711, -0.002142] | better |
| FrameMorrow full prefix, I-JEPA | 0.521723 | -0.002482 [-0.003142, -0.001843] | better |
| FrameMorrow full prefix, DINOv2 | 0.521652 | -0.002411 [-0.003189, -0.001682] | better |
| Compress to Remember, full prefix | 0.504959 | +0.014282 [+0.012686, +0.016070] | worse |
| Compress to Remember, recurrent | 0.507508 | +0.011733 [+0.010210, +0.013374] | worse |

## Modified FetchSlide

64 independent units, 8192 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.570475 [0.544433, 0.597453] |
| Stochastic loss | 0.571111 [0.545207, 0.597921] |
| Greedy success | 42.95 [40.25, 45.56] |
| Stochastic success | 42.89 [40.21, 45.48] |
| Both roles retained | 70.97 [69.93, 72.01] |

### Greedy success, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Fitted future regret | 73.73 | -30.78 [-33.05, -28.50] | worse |
| Fitted fixed survivors | 50.34 | -7.39 [-10.75, -4.11] | worse |
| Fitted KL regret | 72.94 | -29.98 [-32.17, -27.81] | worse |
| Neural imitation, supervised start | 61.50 | -18.55 [-20.23, -16.89] | worse |
| Exact regret, supervised start | 58.86 | -15.91 [-17.35, -14.46] | worse |
| Exact regret, random start | 48.28 | -5.33 [-6.59, -4.07] | worse |
| Neural imitation, random start | 47.92 | -4.96 [-7.33, -2.60] | worse |
| Supervised initialization | 38.60 | +4.35 [+2.14, +6.51] | better |
| Cached sampled regret, supervised start, K=4 | 56.37 | -13.42 [-14.59, -12.22] | worse |
| Cached sampled regret, supervised start, K=40 | 58.11 | -15.16 [-16.78, -13.52] | worse |
| Cached sampled regret, random start, K=4 | 48.31 | -5.35 [-6.43, -4.27] | worse |
| Cached sampled regret, random start, K=40 | 48.24 | -5.29 [-6.44, -4.17] | worse |
| Two-byte GRU | 10.88 | +32.07 [+29.34, +34.70] | better |
| Coverage rule | 72.11 | -29.15 [-33.06, -25.30] | worse |
| Peak rule | 76.12 | -33.17 [-36.02, -30.31] | worse |
| Arrival model | 75.32 | -32.36 [-34.50, -30.18] | worse |
| FIFO | 11.10 | +31.86 [+29.20, +34.35] | better |
| Reservoir | 13.75 | +29.21 [+26.48, +31.84] | better |
| Recent only | 7.84 | +35.12 [+32.24, +37.91] | better |
| Full history | 92.79 | -49.83 [-52.76, -46.78] | worse |

## Cued turn, preliminary validation, 25 eligible frames

This separate validation split contains the original 96 paired scenes. It provides no paired comparison with the held-out scenes.

96 independent units, 192 records per fit.

| Measure | Mean [95% CI] |
|---|---:|
| Greedy loss | 0.112579 [0.108207, 0.117272] |
| Stochastic loss | 0.112372 [0.108015, 0.117077] |
| Route accuracy | 90.36 [87.15, 93.32] |
| Route +3 | 90.45 [87.15, 93.40] |
| Route +6 | 90.28 [86.81, 93.40] |
| Cue retained | 96.70 [94.27, 98.78] |
| MSE +3 | 0.111665 [0.107658, 0.115922] |
| MSE +6 | 0.113492 [0.108522, 0.118917] |

### Greedy loss, lower is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 0.099337 | +0.013242 [+0.009823, +0.016819] | worse |
| Future similarity | 0.123316 | -0.010738 [-0.015458, -0.005724] | better |
| Full history | 0.102940 | +0.009639 [+0.006817, +0.012615] | worse |
| Recent frames only | 0.124967 | -0.012388 [-0.016549, -0.007888] | better |
| Recurrent compression, all 10 starts | 0.098337 | +0.014242 [+0.010457, +0.018248] | worse |

### Route accuracy, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 94.53 | -4.17 [-6.94, -1.48] | worse |
| Future similarity | 56.08 | +34.29 [+29.95, +38.37] | better |
| Full history | 93.84 | -3.47 [-5.73, -1.30] | worse |
| Recent frames only | 50.00 | +40.36 [+37.15, +43.32] | better |
| Recurrent compression, all 10 starts | 87.33 | +3.04 [-0.03, +5.95] | inconclusive |

### Cue retained, higher is better

| Comparator | Mean | Greedy minus comparator [95% CI] | Greedy result |
|---|---:|---:|---|
| Local deletion labels | 100.00 | -3.30 [-5.73, -1.22] | worse |
| Future similarity | 13.72 | +82.99 [+76.91, +88.54] | better |

## Training cost per fit

Counts exclude data preparation, frozen model fitting, feature extraction and collecting physical outcomes. Sharing merges identical memory requests within a minibatch. These counts do not measure throughput.

| Task | Seed | Device | Decisions | Requests | After sharing | Seconds | Peak MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| Motion after occlusion | 17 | cpu | 10,012,800 | 491,520 | 56,560 | 133.8 | — |
| Motion after occlusion | 29 | cpu | 10,012,800 | 491,520 | 58,195 | 136.7 | — |
| Motion after occlusion | 43 | cpu | 10,012,800 | 491,520 | 56,045 | 163.3 | — |
| PushT, clean | 17 | NVIDIA A100-SXM4-80GB | 66,428,640 | 66,428,640 | 9,978,337 | 115.0 | 1213.0 |
| PushT, clean | 29 | cpu | 66,428,640 | 66,428,640 | 18,288,625 | 1421.9 | — |
| PushT, clean | 43 | cpu | 66,428,640 | 66,428,640 | 14,740,553 | 2047.8 | — |
| PushT, distractors | 17 | cpu | 66,428,640 | 66,428,640 | 6,043,577 | 2795.2 | — |
| PushT, distractors | 29 | cpu | 66,428,640 | 66,428,640 | 6,190,809 | 2600.7 | — |
| PushT, distractors | 43 | cpu | 66,428,640 | 66,428,640 | 6,083,848 | 2848.5 | — |
| Modified FetchSlide | 17 | cpu | 15,482,880 | 1,105,920 | 116,995 | 94.0 | — |
| Modified FetchSlide | 29 | cpu | 15,482,880 | 1,105,920 | 115,662 | 126.8 | — |
| Modified FetchSlide | 43 | cpu | 15,482,880 | 1,105,920 | 125,140 | 100.3 | — |
| Cued turn, preliminary validation | 17 | cpu | 11,304,960 | 491,520 | 53,732 | 257.7 | — |
| Cued turn, preliminary validation | 29 | cpu | 11,304,960 | 491,520 | 52,084 | 236.9 | — |
| Cued turn, preliminary validation | 43 | cpu | 11,304,960 | 491,520 | 52,886 | 283.9 | — |
