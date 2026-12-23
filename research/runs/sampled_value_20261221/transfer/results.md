# Sampled backward actor-critic on the three video tasks

Each fit uses the [FetchSlide configuration](../kernel/selection.json) and a frozen world model. The [transfer protocol](protocol.md) fixes the three passes and greedy deployment. The weights are trained separately. See [modified FetchSlide](../kernel/results.md) for robot outcomes.

Each difference subtracts the comparator from the actor on the same evaluation examples. We average siblings and fixed seeds within each independent scene or family and resample these units jointly 20,000 times with seed 190920. Rates are percentages and their changes are percentage points. Only pointwise 95% intervals that exclude zero support an advantage or disadvantage. These splits have been inspected previously. Intervals omit selection, seed uncertainty and multiplicity.

The main measure is greedy MSE. Cued turn also reports route accuracy. PushT weights the last query and the mean of earlier queries equally. Stochastic loss averages 16 sampled paths. The two Gate test lengths share the same fitted checkpoints. Validation uses different scenes.

Comparisons hold evaluation examples fixed. Training costs, initializations and features can differ. Synthetic memory uses learned tokens and full-prefix methods access extra history. A separately trained empty archive changes the predictor. Privileged references can use annotations or realized outcomes. Supervised start in PushT means terminal supervision unless mixed is specified.

## At a glance

The best observed learned frame selector is selected separately for each row from the listed learned policies, including earlier methods from this project. Its interval is descriptive. The detailed tables also include simple rules, compression and extra-history controls.

| Task | Metric | Actor | Best learned selector | Score | Actor minus selector [95% CI] |
|---|---|---:|---|---:|---:|
| Cued turn, 25 frames | Greedy loss | 0.120763 | Local deletion labels | 0.100091 | +0.020672 [+0.014499, +0.026332] |
| Cued turn, 25 frames | Route accuracy | 59.64 | Local deletion labels | 88.80 | -29.17 [-35.16, -22.79] |
| Cued turn, 41 frames | Greedy loss | 0.131075 | Local deletion labels | 0.101116 | +0.029960 [+0.025355, +0.034257] |
| Cued turn, 41 frames | Route accuracy | 51.43 | Local deletion labels | 94.53 | -43.10 [-46.35, -39.32] |
| Motion after occlusion | Greedy loss | 0.014986 | Terminal, reservoir continuation | 0.006387 | +0.008599 [+0.007940, +0.009278] |
| PushT, clean | Greedy loss | 0.406076 | Cached sampled gradient, mixed start | 0.391243 | +0.014833 [+0.010611, +0.019688] |
| PushT, distractors | Greedy loss | 0.521762 | Exact gradient, mixed start | 0.518316 | +0.003446 [+0.002892, +0.004038] |

## Cued turn, 25 eligible frames

64 independent units and 128 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.120763 [0.116097, 0.125327] | 0.123194 | 0.118801 | 0.120293 |
| Stochastic loss | 0.124147 [0.120321, 0.128154] | 0.124231 | 0.123143 | 0.125066 |
| Route accuracy | 59.64 [55.47, 64.19] | 58.59 | 59.38 | 60.94 |
| Route +3 | 59.38 [55.21, 63.81] | 58.59 | 58.59 | 60.94 |
| Route +6 | 59.90 [55.73, 64.32] | 58.59 | 60.16 | 60.94 |
| Cue retained | 19.01 [11.20, 27.34] | 20.31 | 17.97 | 18.75 |
| MSE +3 | 0.121313 [0.116404, 0.126200] | 0.123980 | 0.119308 | 0.120651 |
| MSE +6 | 0.120212 [0.115505, 0.124800] | 0.122408 | 0.118293 | 0.119935 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (73 combinations), route accuracy 95.89.
- Cue missed (311 combinations), route accuracy 51.13.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.111123 | +0.009639 [+0.003582, +0.015462] | worse |
| Previous policy | Tuned sampled gradient | 0.111733 | +0.009029 [+0.003130, +0.014815] | worse |
| Frame selector | Local deletion labels | 0.100091 | +0.020672 [+0.014499, +0.026332] | worse |
| Frame selector | Future similarity | 0.121769 | -0.001006 [-0.004534, +0.002364] | inconclusive |
| Synthetic memory | Recurrent compression, all 10 starts | 0.099229 | +0.021533 [+0.016697, +0.025816] | worse |
| Full-prefix access | Full history | 0.102847 | +0.017916 [+0.012361, +0.022990] | worse |
| Input control | Recent frames only | 0.121996 | -0.001233 [-0.004373, +0.001739] | inconclusive |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 88.54 | -28.91 [-34.64, -22.92] | worse |
| Previous policy | Tuned sampled gradient | 87.37 | -27.73 [-33.59, -21.48] | worse |
| Frame selector | Local deletion labels | 88.80 | -29.17 [-35.16, -22.79] | worse |
| Frame selector | Future similarity | 54.69 | +4.95 [+0.39, +9.77] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 83.18 | -23.54 [-28.57, -18.16] | worse |
| Full-prefix access | Full history | 88.93 | -29.30 [-35.29, -22.92] | worse |
| Input control | Recent frames only | 50.00 | +9.64 [+5.47, +14.19] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 98.18 | -79.17 [-87.24, -70.57] | worse |
| Previous policy | Tuned sampled gradient | 96.88 | -77.86 [-85.94, -69.27] | worse |
| Frame selector | Local deletion labels | 100.00 | -80.99 [-88.80, -72.66] | worse |
| Frame selector | Future similarity | 10.94 | +8.07 [-0.78, +17.45] | inconclusive |

## Cued turn, 41 eligible frames

64 independent units and 128 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.131075 [0.127227, 0.134921] | 0.130137 | 0.128738 | 0.134352 |
| Stochastic loss | 0.129991 [0.126337, 0.133703] | 0.129853 | 0.128921 | 0.131200 |
| Route accuracy | 51.43 [50.26, 52.73] | 51.56 | 52.34 | 50.39 |
| Route +3 | 51.82 [50.52, 53.39] | 52.34 | 52.34 | 50.78 |
| Route +6 | 51.04 [50.00, 52.34] | 50.78 | 52.34 | 50.00 |
| Cue retained | 3.65 [0.78, 7.81] | 3.91 | 3.91 | 3.12 |
| MSE +3 | 0.130851 [0.126999, 0.134682] | 0.130013 | 0.128702 | 0.133837 |
| MSE +6 | 0.131300 [0.126880, 0.135765] | 0.130261 | 0.128773 | 0.134867 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (14 combinations), route accuracy 85.71.
- Cue missed (370 combinations), route accuracy 50.14.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.119248 | +0.011827 [+0.004557, +0.018483] | worse |
| Previous policy | Original sampled gradient | 0.122347 | +0.008728 [+0.000068, +0.016446] | worse |
| Frame selector | Local deletion labels | 0.101116 | +0.029960 [+0.025355, +0.034257] | worse |
| Frame selector | Future similarity | 0.129087 | +0.001989 [-0.000437, +0.004499] | inconclusive |
| Synthetic memory | Recurrent compression, all 10 starts | 0.102054 | +0.029022 [+0.025649, +0.032116] | worse |
| Full-prefix access | Full history | 0.101709 | +0.029367 [+0.025001, +0.033539] | worse |
| Input control | Recent frames only | 0.127428 | +0.003647 [+0.002002, +0.005338] | worse |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 87.11 | -35.68 [-39.58, -31.38] | worse |
| Previous policy | Tuned sampled gradient | 86.98 | -35.55 [-39.71, -30.99] | worse |
| Frame selector | Local deletion labels | 94.53 | -43.10 [-46.35, -39.32] | worse |
| Frame selector | Future similarity | 52.47 | -1.04 [-3.78, +1.31] | inconclusive |
| Synthetic memory | Recurrent compression, all 10 starts | 86.20 | -34.77 [-37.47, -31.32] | worse |
| Full-prefix access | Full history | 93.36 | -41.93 [-45.44, -37.89] | worse |
| Input control | Recent frames only | 50.00 | +1.43 [+0.26, +2.73] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 93.49 | -89.84 [-95.05, -83.33] | worse |
| Previous policy | Tuned sampled gradient | 90.89 | -87.24 [-92.97, -80.47] | worse |
| Frame selector | Local deletion labels | 100.00 | -96.35 [-99.22, -92.19] | worse |
| Frame selector | Future similarity | 4.95 | -1.30 [-6.51, +4.17] | inconclusive |

## Motion after occlusion

512 independent units and 1024 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.014986 [0.014227, 0.015745] | 0.015508 | 0.015027 | 0.014424 |
| Stochastic loss | 0.027351 [0.026243, 0.028460] | 0.027409 | 0.027403 | 0.027241 |
| Both cues retained | 17.06 [14.71, 19.50] | 14.94 | 18.75 | 17.48 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (524 combinations), greedy loss 0.006650.
- Cue missed (2,548 combinations), greedy loss 0.016700.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.006394 | +0.008592 [+0.007932, +0.009267] | worse |
| Previous policy | Tuned sampled gradient | 0.006395 | +0.008591 [+0.007931, +0.009267] | worse |
| Frame selector | Terminal, reservoir continuation | 0.006387 | +0.008599 [+0.007940, +0.009278] | worse |
| Frame selector | Mixed, reservoir continuation | 0.006441 | +0.008545 [+0.007888, +0.009225] | worse |
| Frame selector | Full-forecast imitation | 0.006464 | +0.008522 [+0.007861, +0.009200] | worse |
| Frame selector | Exact policy gradient | 0.006518 | +0.008468 [+0.007800, +0.009149] | worse |
| Frame selector | Mixed, learned continuation | 0.006653 | +0.008333 [+0.007656, +0.009024] | worse |
| Frame selector | PaFu-KV, matched training scenes | 0.010796 | +0.004190 [+0.003501, +0.004875] | worse |
| Rule | Salience threshold | 0.006378 | +0.008608 [+0.007951, +0.009286] | worse |
| Rule | Attention | 0.010799 | +0.004187 [+0.003395, +0.004965] | worse |
| Full-prefix access | Full history | 0.006238 | +0.008748 [+0.008091, +0.009414] | worse |
| Privileged reference | Hindsight pair | 0.002668 | +0.012318 [+0.011642, +0.013002] | worse |
| Privileged reference | Annotated cue pair | 0.006388 | +0.008598 [+0.007938, +0.009279] | worse |

### Both cues retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 98.96 | -81.90 [-84.31, -79.39] | worse |
| Previous policy | Tuned sampled gradient | 98.83 | -81.77 [-84.21, -79.23] | worse |
| Frame selector | Mixed, reservoir continuation | 99.25 | -82.19 [-84.60, -79.69] | worse |
| Frame selector | Terminal, reservoir continuation | 99.15 | -82.10 [-84.51, -79.59] | worse |
| Frame selector | Exact policy gradient | 96.13 | -79.07 [-81.54, -76.53] | worse |
| Frame selector | Mixed, learned continuation | 94.66 | -77.60 [-80.27, -74.84] | worse |
| Frame selector | Full-forecast imitation | 94.60 | -77.54 [-80.24, -74.74] | worse |
| Frame selector | PaFu-KV, matched training scenes | 25.42 | -8.37 [-11.65, -5.01] | worse |

## PushT, clean

32 independent units and 96 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.406076 [0.384432, 0.429666] | 0.401453 | 0.410394 | 0.406381 |
| Stochastic loss | 0.406820 [0.384629, 0.430856] | 0.401179 | 0.413004 | 0.406276 |
| Final MSE | 0.638460 [0.597601, 0.682603] | 0.629289 | 0.646707 | 0.639385 |
| Earlier MSE | 0.173692 [0.165917, 0.182414] | 0.173618 | 0.174081 | 0.173377 |
| Final MSE +6 | 0.431353 [0.380913, 0.488784] | 0.425214 | 0.439828 | 0.429017 |
| Final MSE +12 | 0.845567 [0.776130, 0.921142] | 0.833363 | 0.853587 | 0.849752 |

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.397582 | +0.008494 [+0.004072, +0.012858] | worse |
| Previous policy | Tuned sampled gradient | 0.397646 | +0.008430 [+0.004823, +0.012234] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.391243 | +0.014833 [+0.010611, +0.019688] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.391547 | +0.014529 [+0.010155, +0.019445] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.391853 | +0.014223 [+0.010308, +0.018471] | worse |
| Frame selector | Exact gradient, supervised start | 0.392753 | +0.013323 [+0.008394, +0.018548] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.392931 | +0.013145 [+0.008802, +0.018073] | worse |
| Frame selector | Full-forecast imitation, random start | 0.393040 | +0.013036 [+0.008922, +0.017644] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.393232 | +0.012844 [+0.009457, +0.016403] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.393316 | +0.012759 [+0.008778, +0.017039] | worse |
| Frame selector | Exact gradient, mixed start | 0.393534 | +0.012542 [+0.008800, +0.016566] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.393618 | +0.012458 [+0.008808, +0.016291] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.393797 | +0.012279 [+0.008877, +0.015798] | worse |
| Frame selector | Cached sampled gradient, random start | 0.395850 | +0.010226 [+0.006620, +0.014032] | worse |
| Frame selector | Supervision only, mixed start | 0.395969 | +0.010107 [+0.006900, +0.013583] | worse |
| Frame selector | Continued supervision, mixed start | 0.397163 | +0.008913 [+0.005867, +0.012189] | worse |
| Frame selector | Supervision only, terminal start | 0.397312 | +0.008764 [+0.005527, +0.012175] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.397796 | +0.008280 [+0.004162, +0.012607] | worse |
| Frame selector | Exact gradient, random start | 0.398104 | +0.007972 [+0.004563, +0.011824] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.398215 | +0.007861 [+0.004913, +0.010952] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.398225 | +0.007851 [+0.004448, +0.011305] | worse |
| Frame selector | Continued supervision | 0.398448 | +0.007628 [+0.004452, +0.010987] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.398580 | +0.007496 [+0.004346, +0.010838] | worse |
| Frame selector | Auxiliary attention | 0.405397 | +0.000679 [-0.002227, +0.003498] | inconclusive |
| Frame selector | PaFu-KV rescoring | 0.405584 | +0.000492 [-0.001890, +0.003099] | inconclusive |
| Frame selector | SPACE, last command | 0.405794 | +0.000282 [-0.002839, +0.002889] | inconclusive |
| Frame selector | SPACE, short | 0.405949 | +0.000127 [-0.002962, +0.002661] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.406016 | +0.000060 [-0.003030, +0.002596] | inconclusive |
| Frame selector | SPACE, code settings | 0.406045 | +0.000031 [-0.003084, +0.002638] | inconclusive |
| Frame selector | Auxiliary attention, all queries | 0.406860 | -0.000784 [-0.003899, +0.002205] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.407126 | -0.001050 [-0.003642, +0.000871] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.407330 | -0.001254 [-0.003771, +0.000651] | inconclusive |
| Frame selector | PaFu-KV write once, all queries | 0.407559 | -0.001483 [-0.004513, +0.001540] | inconclusive |
| Frame selector | PaFu-KV rescoring, all queries | 0.407559 | -0.001483 [-0.004448, +0.001482] | inconclusive |
| Frame selector | PaFu-KV write once | 0.407578 | -0.001502 [-0.004552, +0.001532] | inconclusive |
| Rule | Visual diversity | 0.396505 | +0.009571 [+0.005747, +0.013650] | worse |
| Rule | Maximum distance | 0.396820 | +0.009256 [+0.006160, +0.012580] | worse |
| Rule | SPACE reservoir control | 0.405949 | +0.000127 [-0.002962, +0.002661] | inconclusive |
| Rule | Prediction surprise | 0.406351 | -0.000275 [-0.002619, +0.001624] | inconclusive |
| Rule | FIFO | 0.406490 | -0.000414 [-0.002905, +0.001398] | inconclusive |
| Rule | Uniform reservoir | 0.406633 | -0.000557 [-0.003158, +0.001389] | inconclusive |
| Rule | WEAVER sparse | 0.406667 | -0.000591 [-0.003027, +0.001190] | inconclusive |
| Rule | Temporal buckets | 0.408232 | -0.002156 [-0.005177, +0.000118] | inconclusive |
| Rule | First and last | 0.408232 | -0.002156 [-0.005177, +0.000118] | inconclusive |
| Rule | First two | 0.408606 | -0.002530 [-0.005873, +0.000050] | inconclusive |
| Synthetic memory | Compress to Remember, recurrent | 0.399868 | +0.006208 [+0.003112, +0.009325] | worse |
| Full-prefix access | Full history | 0.328649 | +0.077427 [+0.055717, +0.099262] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.335418 | +0.070658 [+0.050932, +0.090476] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.407460 | -0.001384 [-0.003901, +0.000481] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.407922 | -0.001846 [-0.004424, +0.000148] | inconclusive |
| Input control | Separately trained empty archive | 0.396262 | +0.009814 [+0.006373, +0.013110] | worse |
| Input control | Masked archive | 0.404921 | +0.001155 [-0.001712, +0.003708] | inconclusive |
| Input control | Recent frames only | 0.413148 | -0.007072 [-0.011293, -0.003384] | better |
| Privileged reference | Hindsight pair | 0.376618 | +0.029458 [+0.024580, +0.034840] | worse |
| Privileged reference | Hindsight path | 0.377444 | +0.028632 [+0.023786, +0.033971] | worse |

### Earlier MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.173645 | +0.000046 [-0.000265, +0.000401] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.173673 | +0.000019 [-0.000310, +0.000388] | inconclusive |
| Frame selector | Exact gradient, supervised start | 0.173134 | +0.000557 [+0.000218, +0.000938] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.173201 | +0.000490 [+0.000196, +0.000820] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.173202 | +0.000489 [+0.000181, +0.000833] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.173211 | +0.000481 [+0.000172, +0.000828] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.173230 | +0.000462 [+0.000174, +0.000786] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.173231 | +0.000460 [+0.000151, +0.000821] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.173273 | +0.000419 [+0.000115, +0.000756] | worse |
| Frame selector | Supervision only, mixed start | 0.173292 | +0.000400 [+0.000129, +0.000722] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.173318 | +0.000374 [+0.000072, +0.000717] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.173328 | +0.000364 [+0.000064, +0.000728] | worse |
| Frame selector | Full-forecast imitation, random start | 0.173342 | +0.000350 [+0.000029, +0.000717] | worse |
| Frame selector | Exact gradient, mixed start | 0.173364 | +0.000328 [+0.000094, +0.000576] | worse |
| Frame selector | Supervision only, terminal start | 0.173369 | +0.000322 [+0.000119, +0.000538] | worse |
| Frame selector | Continued supervision | 0.173384 | +0.000308 [+0.000102, +0.000529] | worse |
| Frame selector | Continued supervision, mixed start | 0.173406 | +0.000286 [+0.000035, +0.000606] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.173416 | +0.000276 [+0.000080, +0.000489] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.173425 | +0.000266 [+0.000039, +0.000569] | worse |
| Frame selector | Cached sampled gradient, random start | 0.173477 | +0.000214 [-0.000108, +0.000572] | inconclusive |
| Frame selector | SPACE, last command | 0.173557 | +0.000135 [-0.000003, +0.000274] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.173604 | +0.000088 [-0.000052, +0.000226] | inconclusive |
| Frame selector | SPACE, code settings | 0.173605 | +0.000087 [-0.000054, +0.000226] | inconclusive |
| Frame selector | SPACE, short | 0.173605 | +0.000087 [-0.000054, +0.000226] | inconclusive |
| Frame selector | Exact gradient, random start | 0.173640 | +0.000052 [-0.000250, +0.000403] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.173648 | +0.000044 [-0.000090, +0.000189] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.173652 | +0.000039 [-0.000103, +0.000192] | inconclusive |
| Frame selector | Exact gradient, random start, final loss | 0.173718 | -0.000026 [-0.000299, +0.000264] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.173747 | -0.000055 [-0.000352, +0.000309] | inconclusive |
| Frame selector | Auxiliary attention | 0.174602 | -0.000910 [-0.001191, -0.000617] | better |
| Frame selector | PaFu-KV rescoring | 0.174739 | -0.001047 [-0.001365, -0.000707] | better |
| Frame selector | Auxiliary attention, all queries | 0.174935 | -0.001244 [-0.001583, -0.000848] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.175011 | -0.001319 [-0.001666, -0.000919] | better |
| Frame selector | PaFu-KV write once, all queries | 0.175034 | -0.001342 [-0.001698, -0.000927] | better |
| Frame selector | PaFu-KV write once | 0.175035 | -0.001343 [-0.001699, -0.000930] | better |
| Rule | Prediction surprise | 0.173554 | +0.000138 [-0.000025, +0.000319] | inconclusive |
| Rule | Visual diversity | 0.173600 | +0.000091 [-0.000205, +0.000437] | inconclusive |
| Rule | SPACE reservoir control | 0.173605 | +0.000087 [-0.000054, +0.000226] | inconclusive |
| Rule | Maximum distance | 0.173638 | +0.000054 [-0.000241, +0.000393] | inconclusive |
| Rule | WEAVER sparse | 0.173647 | +0.000045 [-0.000075, +0.000165] | inconclusive |
| Rule | FIFO | 0.173704 | -0.000013 [-0.000134, +0.000111] | inconclusive |
| Rule | Uniform reservoir | 0.173711 | -0.000020 [-0.000137, +0.000100] | inconclusive |
| Rule | First and last | 0.173723 | -0.000031 [-0.000314, +0.000190] | inconclusive |
| Rule | Temporal buckets | 0.173723 | -0.000031 [-0.000314, +0.000190] | inconclusive |
| Rule | First two | 0.173793 | -0.000102 [-0.000377, +0.000110] | inconclusive |
| Synthetic memory | Compress to Remember, recurrent | 0.172925 | +0.000766 [+0.000507, +0.001028] | worse |
| Full-prefix access | Full history | 0.167716 | +0.005976 [+0.003848, +0.008077] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.168852 | +0.004839 [+0.003123, +0.006598] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.173675 | +0.000017 [-0.000127, +0.000168] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.173724 | -0.000033 [-0.000184, +0.000122] | inconclusive |
| Input control | Separately trained empty archive | 0.171443 | +0.002249 [+0.001602, +0.002863] | worse |
| Input control | Masked archive | 0.173499 | +0.000193 [-0.000043, +0.000471] | inconclusive |
| Input control | Recent frames only | 0.178443 | -0.004751 [-0.005471, -0.004024] | better |
| Privileged reference | Hindsight pair | 0.170586 | +0.003106 [+0.002648, +0.003610] | worse |
| Privileged reference | Hindsight path | 0.172218 | +0.001473 [+0.001097, +0.001886] | worse |

### Final MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.621518 | +0.016942 [+0.008171, +0.025534] | worse |
| Previous policy | Tuned sampled gradient | 0.621619 | +0.016842 [+0.009793, +0.024333] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.609274 | +0.029186 [+0.020909, +0.038739] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.609865 | +0.028595 [+0.019987, +0.038262] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.610505 | +0.027955 [+0.020250, +0.036329] | worse |
| Frame selector | Exact gradient, supervised start | 0.612371 | +0.026089 [+0.016371, +0.036409] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.612659 | +0.025801 [+0.017295, +0.035420] | worse |
| Frame selector | Full-forecast imitation, random start | 0.612737 | +0.025723 [+0.017637, +0.034788] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.613191 | +0.025269 [+0.018660, +0.032248] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.613402 | +0.025059 [+0.017240, +0.033488] | worse |
| Frame selector | Exact gradient, mixed start | 0.613705 | +0.024755 [+0.017377, +0.032681] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.613917 | +0.024543 [+0.017374, +0.032048] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.614265 | +0.024195 [+0.017536, +0.031109] | worse |
| Frame selector | Cached sampled gradient, random start | 0.618223 | +0.020237 [+0.013138, +0.027724] | worse |
| Frame selector | Supervision only, mixed start | 0.618647 | +0.019814 [+0.013514, +0.026607] | worse |
| Frame selector | Continued supervision, mixed start | 0.620920 | +0.017541 [+0.011556, +0.023975] | worse |
| Frame selector | Supervision only, terminal start | 0.621255 | +0.017205 [+0.010740, +0.023932] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.621846 | +0.016615 [+0.008441, +0.025208] | worse |
| Frame selector | Exact gradient, random start | 0.622568 | +0.015893 [+0.009179, +0.023472] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.622733 | +0.015728 [+0.009001, +0.022545] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.623004 | +0.015456 [+0.009642, +0.021523] | worse |
| Frame selector | Continued supervision | 0.623512 | +0.014948 [+0.008640, +0.021596] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.623744 | +0.014716 [+0.008474, +0.021310] | worse |
| Frame selector | Auxiliary attention | 0.636191 | +0.002269 [-0.003446, +0.007833] | inconclusive |
| Frame selector | PaFu-KV rescoring | 0.636430 | +0.002030 [-0.002740, +0.007240] | inconclusive |
| Frame selector | SPACE, last command | 0.638031 | +0.000429 [-0.005779, +0.005586] | inconclusive |
| Frame selector | SPACE, short | 0.638292 | +0.000168 [-0.005999, +0.005192] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.638429 | +0.000031 [-0.006142, +0.005045] | inconclusive |
| Frame selector | SPACE, code settings | 0.638484 | -0.000024 [-0.006263, +0.005143] | inconclusive |
| Frame selector | Auxiliary attention, all queries | 0.638785 | -0.000324 [-0.006427, +0.005593] | inconclusive |
| Frame selector | PaFu-KV write once, all queries | 0.640084 | -0.001624 [-0.007547, +0.004310] | inconclusive |
| Frame selector | PaFu-KV rescoring, all queries | 0.640107 | -0.001647 [-0.007445, +0.004180] | inconclusive |
| Frame selector | PaFu-KV write once | 0.640122 | -0.001661 [-0.007645, +0.004301] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.640599 | -0.002139 [-0.007407, +0.001680] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.641013 | -0.002552 [-0.007649, +0.001235] | inconclusive |
| Rule | Visual diversity | 0.619409 | +0.019051 [+0.011487, +0.027099] | worse |
| Rule | Maximum distance | 0.620003 | +0.018457 [+0.012346, +0.025028] | worse |
| Rule | SPACE reservoir control | 0.638292 | +0.000168 [-0.005999, +0.005192] | inconclusive |
| Rule | Prediction surprise | 0.639148 | -0.000687 [-0.005442, +0.003089] | inconclusive |
| Rule | FIFO | 0.639276 | -0.000816 [-0.005833, +0.002803] | inconclusive |
| Rule | Uniform reservoir | 0.639555 | -0.001095 [-0.006342, +0.002786] | inconclusive |
| Rule | WEAVER sparse | 0.639687 | -0.001227 [-0.006136, +0.002319] | inconclusive |
| Rule | Temporal buckets | 0.642740 | -0.004280 [-0.010324, +0.000223] | inconclusive |
| Rule | First and last | 0.642740 | -0.004280 [-0.010324, +0.000223] | inconclusive |
| Rule | First two | 0.643418 | -0.004958 [-0.011633, +0.000134] | inconclusive |
| Synthetic memory | Compress to Remember, recurrent | 0.626811 | +0.011649 [+0.005450, +0.017875] | worse |
| Full-prefix access | Full history | 0.489582 | +0.148878 [+0.107143, +0.190951] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.501984 | +0.136476 [+0.098439, +0.174664] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.641245 | -0.002785 [-0.007884, +0.000938] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.642119 | -0.003659 [-0.008867, +0.000306] | inconclusive |
| Input control | Separately trained empty archive | 0.621081 | +0.017380 [+0.010341, +0.024018] | worse |
| Input control | Masked archive | 0.636342 | +0.002118 [-0.003576, +0.007195] | inconclusive |
| Input control | Recent frames only | 0.647853 | -0.009393 [-0.017799, -0.001936] | better |
| Privileged reference | Hindsight pair | 0.582649 | +0.055811 [+0.046387, +0.066301] | worse |
| Privileged reference | Hindsight path | 0.582670 | +0.055790 [+0.046364, +0.066280] | worse |

## PushT, distractors

32 independent units and 96 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.521762 [0.497918, 0.547143] | 0.525249 | 0.519590 | 0.520449 |
| Stochastic loss | 0.522082 [0.498113, 0.547552] | 0.525331 | 0.520175 | 0.520740 |
| Final MSE | 0.568538 [0.529873, 0.609507] | 0.571186 | 0.566368 | 0.568062 |
| Earlier MSE | 0.474986 [0.459524, 0.491632] | 0.479312 | 0.472812 | 0.472836 |
| Final MSE +6 | 0.394856 [0.345888, 0.452399] | 0.396742 | 0.393823 | 0.394002 |
| Final MSE +12 | 0.742221 [0.679819, 0.808122] | 0.745630 | 0.738912 | 0.742121 |

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.519109 | +0.002654 [+0.002109, +0.003238] | worse |
| Previous policy | Original sampled gradient | 0.519241 | +0.002522 [+0.001944, +0.003149] | worse |
| Frame selector | Exact gradient, mixed start | 0.518316 | +0.003446 [+0.002892, +0.004038] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.518436 | +0.003326 [+0.002828, +0.003859] | worse |
| Frame selector | Supervision only, mixed start | 0.518436 | +0.003326 [+0.002790, +0.003895] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.518464 | +0.003298 [+0.002683, +0.003968] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.518488 | +0.003274 [+0.002684, +0.003953] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.518551 | +0.003211 [+0.002654, +0.003855] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.518666 | +0.003096 [+0.002589, +0.003664] | worse |
| Frame selector | Exact gradient, supervised start | 0.518682 | +0.003081 [+0.002541, +0.003682] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.518773 | +0.002990 [+0.002448, +0.003542] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.518790 | +0.002973 [+0.002447, +0.003564] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.518791 | +0.002971 [+0.002384, +0.003597] | worse |
| Frame selector | Continued supervision | 0.518921 | +0.002841 [+0.002303, +0.003408] | worse |
| Frame selector | Continued supervision, mixed start | 0.518933 | +0.002829 [+0.002302, +0.003376] | worse |
| Frame selector | Full-forecast imitation, random start | 0.519009 | +0.002753 [+0.002193, +0.003388] | worse |
| Frame selector | Cached sampled gradient, random start | 0.519030 | +0.002732 [+0.002114, +0.003404] | worse |
| Frame selector | Exact gradient, random start | 0.519067 | +0.002696 [+0.002131, +0.003291] | worse |
| Frame selector | Supervision only, terminal start | 0.519227 | +0.002535 [+0.002028, +0.003088] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.519289 | +0.002473 [+0.001926, +0.003048] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.519558 | +0.002205 [+0.001730, +0.002706] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.519651 | +0.002112 [+0.001678, +0.002557] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.519715 | +0.002047 [+0.001592, +0.002537] | worse |
| Frame selector | SPACE, code settings | 0.521296 | +0.000467 [+0.000188, +0.000739] | worse |
| Frame selector | SPACE, short | 0.521304 | +0.000458 [+0.000177, +0.000732] | worse |
| Frame selector | SPACE, reservoir continuation | 0.521305 | +0.000457 [+0.000177, +0.000730] | worse |
| Frame selector | SPACE, last command | 0.521328 | +0.000434 [+0.000161, +0.000705] | worse |
| Frame selector | Auxiliary attention, all queries | 0.522001 | -0.000238 [-0.000609, +0.000110] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.522004 | -0.000242 [-0.000616, +0.000157] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.522131 | -0.000368 [-0.000691, -0.000063] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.522178 | -0.000416 [-0.000818, -0.000018] | better |
| Frame selector | PaFu-KV rescoring | 0.522664 | -0.000901 [-0.001356, -0.000446] | better |
| Frame selector | Auxiliary attention | 0.522687 | -0.000924 [-0.001420, -0.000444] | better |
| Frame selector | PaFu-KV write once | 0.522925 | -0.001162 [-0.001730, -0.000624] | better |
| Frame selector | PaFu-KV write once, all queries | 0.522959 | -0.001196 [-0.001749, -0.000675] | better |
| Rule | First two | 0.519966 | +0.001796 [+0.001209, +0.002485] | worse |
| Rule | Maximum distance | 0.520752 | +0.001010 [+0.000508, +0.001521] | worse |
| Rule | First and last | 0.520754 | +0.001008 [+0.000527, +0.001591] | worse |
| Rule | Temporal buckets | 0.520754 | +0.001008 [+0.000527, +0.001591] | worse |
| Rule | Visual diversity | 0.521125 | +0.000638 [+0.000038, +0.001239] | worse |
| Rule | Prediction surprise | 0.521247 | +0.000515 [+0.000059, +0.000997] | worse |
| Rule | SPACE reservoir control | 0.521304 | +0.000458 [+0.000177, +0.000732] | worse |
| Rule | Uniform reservoir | 0.521360 | +0.000403 [+0.000212, +0.000589] | worse |
| Rule | FIFO | 0.522056 | -0.000293 [-0.000565, -0.000020] | better |
| Rule | WEAVER sparse | 0.522092 | -0.000330 [-0.000559, -0.000108] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.507508 | +0.014254 [+0.012515, +0.016135] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.504959 | +0.016803 [+0.014966, +0.018818] | worse |
| Full-prefix access | Full history | 0.505776 | +0.015987 [+0.014061, +0.018113] | worse |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.521652 | +0.000110 [-0.000181, +0.000415] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.521723 | +0.000040 [-0.000298, +0.000414] | inconclusive |
| Input control | Separately trained empty archive | 0.510343 | +0.011419 [+0.009670, +0.013315] | worse |
| Input control | Masked archive | 0.515598 | +0.006164 [+0.005028, +0.007335] | worse |
| Input control | Recent frames only | 0.536695 | -0.014932 [-0.017494, -0.012367] | better |
| Privileged reference | Hindsight pair | 0.512702 | +0.009061 [+0.008474, +0.009691] | worse |
| Privileged reference | Hindsight path | 0.514819 | +0.006943 [+0.006377, +0.007570] | worse |

### Earlier MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.471970 | +0.003016 [+0.002339, +0.003713] | worse |
| Previous policy | Tuned sampled gradient | 0.472091 | +0.002895 [+0.002328, +0.003479] | worse |
| Frame selector | Exact gradient, mixed start | 0.471271 | +0.003716 [+0.003045, +0.004422] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.471284 | +0.003702 [+0.003047, +0.004380] | worse |
| Frame selector | Supervision only, mixed start | 0.471312 | +0.003674 [+0.002982, +0.004401] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.471376 | +0.003610 [+0.002892, +0.004354] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.471461 | +0.003525 [+0.002859, +0.004256] | worse |
| Frame selector | Exact gradient, supervised start | 0.471586 | +0.003401 [+0.002727, +0.004145] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.471627 | +0.003359 [+0.002722, +0.004049] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.471644 | +0.003342 [+0.002702, +0.004073] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.471826 | +0.003160 [+0.002475, +0.003895] | worse |
| Frame selector | Continued supervision | 0.471857 | +0.003129 [+0.002498, +0.003799] | worse |
| Frame selector | Continued supervision, mixed start | 0.471917 | +0.003069 [+0.002486, +0.003681] | worse |
| Frame selector | Cached sampled gradient, random start | 0.471944 | +0.003042 [+0.002352, +0.003791] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.472013 | +0.002973 [+0.002287, +0.003722] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.472017 | +0.002970 [+0.002333, +0.003658] | worse |
| Frame selector | Full-forecast imitation, random start | 0.472037 | +0.002950 [+0.002270, +0.003700] | worse |
| Frame selector | Exact gradient, random start | 0.472062 | +0.002924 [+0.002288, +0.003593] | worse |
| Frame selector | Supervision only, terminal start | 0.472444 | +0.002542 [+0.001953, +0.003186] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.472553 | +0.002433 [+0.001857, +0.003029] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.472620 | +0.002366 [+0.001790, +0.002973] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.472841 | +0.002146 [+0.001602, +0.002724] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.472867 | +0.002120 [+0.001616, +0.002666] | worse |
| Frame selector | SPACE, short | 0.474506 | +0.000481 [+0.000097, +0.000869] | worse |
| Frame selector | SPACE, reservoir continuation | 0.474508 | +0.000478 [+0.000096, +0.000866] | worse |
| Frame selector | SPACE, code settings | 0.474509 | +0.000477 [+0.000096, +0.000866] | worse |
| Frame selector | SPACE, last command | 0.474533 | +0.000453 [+0.000077, +0.000838] | worse |
| Frame selector | FrameMorrow online, DINOv2 | 0.474844 | +0.000142 [-0.000162, +0.000462] | inconclusive |
| Frame selector | Auxiliary attention, all queries | 0.475066 | -0.000080 [-0.000422, +0.000273] | inconclusive |
| Frame selector | PaFu-KV rescoring, all queries | 0.475082 | -0.000096 [-0.000559, +0.000396] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.475135 | -0.000148 [-0.000611, +0.000297] | inconclusive |
| Frame selector | Auxiliary attention | 0.475790 | -0.000804 [-0.001375, -0.000249] | better |
| Frame selector | PaFu-KV rescoring | 0.475830 | -0.000844 [-0.001415, -0.000270] | better |
| Frame selector | PaFu-KV write once, all queries | 0.475951 | -0.000965 [-0.001624, -0.000329] | better |
| Frame selector | PaFu-KV write once | 0.476000 | -0.001014 [-0.001733, -0.000328] | better |
| Rule | First two | 0.473407 | +0.001580 [+0.000813, +0.002469] | worse |
| Rule | Maximum distance | 0.473904 | +0.001083 [+0.000497, +0.001726] | worse |
| Rule | Temporal buckets | 0.474073 | +0.000913 [+0.000283, +0.001620] | worse |
| Rule | First and last | 0.474073 | +0.000913 [+0.000283, +0.001620] | worse |
| Rule | Prediction surprise | 0.474193 | +0.000793 [+0.000228, +0.001400] | worse |
| Rule | Visual diversity | 0.474322 | +0.000664 [-0.000031, +0.001388] | inconclusive |
| Rule | Uniform reservoir | 0.474424 | +0.000562 [+0.000237, +0.000910] | worse |
| Rule | SPACE reservoir control | 0.474506 | +0.000481 [+0.000097, +0.000869] | worse |
| Rule | FIFO | 0.475141 | -0.000154 [-0.000445, +0.000142] | inconclusive |
| Rule | WEAVER sparse | 0.475208 | -0.000222 [-0.000526, +0.000086] | inconclusive |
| Synthetic memory | Compress to Remember, recurrent | 0.454665 | +0.020321 [+0.017576, +0.023287] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.450984 | +0.024002 [+0.021180, +0.027033] | worse |
| Full-prefix access | Full history | 0.453282 | +0.021705 [+0.018618, +0.024949] | worse |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.474723 | +0.000264 [-0.000099, +0.000658] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.474901 | +0.000085 [-0.000387, +0.000557] | inconclusive |
| Input control | Separately trained empty archive | 0.462168 | +0.012818 [+0.010164, +0.015498] | worse |
| Input control | Masked archive | 0.468113 | +0.006874 [+0.005113, +0.008624] | worse |
| Input control | Recent frames only | 0.491201 | -0.016215 [-0.018816, -0.013659] | better |
| Privileged reference | Hindsight pair | 0.465050 | +0.009936 [+0.009199, +0.010687] | worse |
| Privileged reference | Hindsight path | 0.468638 | +0.006349 [+0.005653, +0.007105] | worse |

### Final MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.566126 | +0.002412 [+0.001586, +0.003319] | worse |
| Previous policy | Original sampled gradient | 0.566512 | +0.002027 [+0.001239, +0.002939] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.565332 | +0.003207 [+0.002450, +0.004032] | worse |
| Frame selector | Exact gradient, mixed start | 0.565362 | +0.003176 [+0.002413, +0.003965] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.565551 | +0.002987 [+0.002159, +0.003898] | worse |
| Frame selector | Supervision only, mixed start | 0.565560 | +0.002978 [+0.002288, +0.003686] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.565563 | +0.002976 [+0.002251, +0.003762] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.565570 | +0.002969 [+0.002191, +0.003788] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.565588 | +0.002950 [+0.002236, +0.003702] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.565641 | +0.002898 [+0.002085, +0.003792] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.565704 | +0.002834 [+0.002131, +0.003589] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.565719 | +0.002819 [+0.002129, +0.003535] | worse |
| Frame selector | Exact gradient, supervised start | 0.565778 | +0.002761 [+0.001998, +0.003560] | worse |
| Frame selector | Continued supervision, mixed start | 0.565949 | +0.002590 [+0.001877, +0.003316] | worse |
| Frame selector | Full-forecast imitation, random start | 0.565982 | +0.002557 [+0.001814, +0.003360] | worse |
| Frame selector | Continued supervision | 0.565986 | +0.002553 [+0.001785, +0.003394] | worse |
| Frame selector | Supervision only, terminal start | 0.566011 | +0.002528 [+0.001797, +0.003272] | worse |
| Frame selector | Full-forecast imitation, random start, final loss | 0.566025 | +0.002514 [+0.001732, +0.003327] | worse |
| Frame selector | Exact gradient, random start | 0.566071 | +0.002468 [+0.001711, +0.003288] | worse |
| Frame selector | Cached sampled gradient, random start | 0.566116 | +0.002422 [+0.001597, +0.003309] | worse |
| Frame selector | Exact gradient, random start, final loss | 0.566434 | +0.002104 [+0.001483, +0.002730] | worse |
| Frame selector | Continued supervision, mixed start, final loss | 0.566495 | +0.002044 [+0.001451, +0.002644] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.566589 | +0.001949 [+0.001374, +0.002542] | worse |
| Frame selector | SPACE, code settings | 0.568082 | +0.000456 [+0.000065, +0.000843] | worse |
| Frame selector | SPACE, reservoir continuation | 0.568102 | +0.000437 [+0.000046, +0.000823] | worse |
| Frame selector | SPACE, short | 0.568102 | +0.000436 [+0.000045, +0.000823] | worse |
| Frame selector | SPACE, last command | 0.568124 | +0.000415 [+0.000027, +0.000797] | worse |
| Frame selector | FrameMorrow online, I-JEPA | 0.568874 | -0.000336 [-0.000880, +0.000224] | inconclusive |
| Frame selector | Auxiliary attention, all queries | 0.568935 | -0.000397 [-0.000938, +0.000108] | inconclusive |
| Frame selector | PaFu-KV rescoring, all queries | 0.569274 | -0.000736 [-0.001243, -0.000250] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.569417 | -0.000879 [-0.001372, -0.000403] | better |
| Frame selector | PaFu-KV rescoring | 0.569497 | -0.000959 [-0.001507, -0.000451] | better |
| Frame selector | Auxiliary attention | 0.569583 | -0.001044 [-0.001662, -0.000465] | better |
| Frame selector | PaFu-KV write once | 0.569849 | -0.001311 [-0.001924, -0.000756] | better |
| Frame selector | PaFu-KV write once, all queries | 0.569966 | -0.001428 [-0.002030, -0.000893] | better |
| Rule | First two | 0.566526 | +0.002013 [+0.001275, +0.002805] | worse |
| Rule | First and last | 0.567435 | +0.001104 [+0.000508, +0.001762] | worse |
| Rule | Temporal buckets | 0.567435 | +0.001104 [+0.000508, +0.001762] | worse |
| Rule | Maximum distance | 0.567601 | +0.000938 [+0.000364, +0.001515] | worse |
| Rule | Visual diversity | 0.567927 | +0.000611 [-0.000023, +0.001253] | inconclusive |
| Rule | SPACE reservoir control | 0.568102 | +0.000436 [+0.000045, +0.000823] | worse |
| Rule | Uniform reservoir | 0.568295 | +0.000243 [-0.000041, +0.000506] | inconclusive |
| Rule | Prediction surprise | 0.568302 | +0.000237 [-0.000291, +0.000766] | inconclusive |
| Rule | FIFO | 0.568971 | -0.000432 [-0.000852, -0.000017] | better |
| Rule | WEAVER sparse | 0.568977 | -0.000439 [-0.000773, -0.000082] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.560351 | +0.008187 [+0.006164, +0.010227] | worse |
| Full-prefix access | Full history | 0.558270 | +0.010269 [+0.007901, +0.012555] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.558934 | +0.009604 [+0.007432, +0.011784] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.568544 | -0.000006 [-0.000520, +0.000536] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.568582 | -0.000043 [-0.000485, +0.000372] | inconclusive |
| Input control | Separately trained empty archive | 0.558518 | +0.010021 [+0.007789, +0.012261] | worse |
| Input control | Masked archive | 0.563083 | +0.005455 [+0.003836, +0.007138] | worse |
| Input control | Recent frames only | 0.582189 | -0.013650 [-0.017926, -0.009339] | better |
| Privileged reference | Hindsight pair | 0.560353 | +0.008185 [+0.007372, +0.009039] | worse |
| Privileged reference | Hindsight path | 0.561001 | +0.007538 [+0.006648, +0.008466] | worse |

## Cued turn, preliminary validation, 25 eligible frames

96 independent units and 192 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.121545 [0.117821, 0.125227] | 0.120067 | 0.121568 | 0.122999 |
| Stochastic loss | 0.123740 [0.120393, 0.127137] | 0.123679 | 0.122700 | 0.124841 |
| Route accuracy | 62.07 [58.42, 65.97] | 65.10 | 60.16 | 60.94 |
| Route +3 | 61.81 [58.16, 65.62] | 65.10 | 59.38 | 60.94 |
| Route +6 | 62.33 [58.51, 66.32] | 65.10 | 60.94 | 60.94 |
| Cue retained | 24.83 [17.36, 32.64] | 29.17 | 23.96 | 21.35 |
| MSE +3 | 0.122663 [0.118994, 0.126295] | 0.121116 | 0.123007 | 0.123867 |
| MSE +6 | 0.120426 [0.116399, 0.124436] | 0.119018 | 0.120129 | 0.122132 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (143 combinations), route accuracy 97.90.
- Cue missed (433 combinations), route accuracy 50.23.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.110874 | +0.010670 [+0.005777, +0.015313] | worse |
| Previous policy | Original sampled gradient | 0.112579 | +0.008966 [+0.004227, +0.013509] | worse |
| Frame selector | Local deletion labels | 0.099337 | +0.022208 [+0.017775, +0.026232] | worse |
| Frame selector | Future similarity | 0.123316 | -0.001772 [-0.004927, +0.001299] | inconclusive |
| Synthetic memory | Recurrent compression, all 10 starts | 0.098337 | +0.023208 [+0.020410, +0.025953] | worse |
| Full-prefix access | Full history | 0.102940 | +0.018605 [+0.014543, +0.022401] | worse |
| Input control | Recent frames only | 0.124967 | -0.003422 [-0.006135, -0.000840] | better |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 90.80 | -28.73 [-33.25, -24.05] | worse |
| Previous policy | Original sampled gradient | 90.36 | -28.30 [-32.81, -23.61] | worse |
| Frame selector | Local deletion labels | 94.53 | -32.47 [-36.72, -27.95] | worse |
| Frame selector | Future similarity | 56.08 | +5.99 [+1.48, +10.59] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 87.33 | -25.26 [-29.03, -21.19] | worse |
| Full-prefix access | Full history | 93.84 | -31.77 [-36.11, -27.17] | worse |
| Input control | Recent frames only | 50.00 | +12.07 [+8.42, +15.97] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 97.57 | -72.74 [-80.38, -64.58] | worse |
| Previous policy | Original sampled gradient | 96.70 | -71.88 [-79.69, -63.72] | worse |
| Frame selector | Local deletion labels | 100.00 | -75.17 [-82.64, -67.36] | worse |
| Frame selector | Future similarity | 13.72 | +11.11 [+2.08, +20.49] | better |

## Training work

Gate holdout reuses the validation weights. Requests count visited memories at scored queries. Forecasts merge identical requests within a pass. The motion adapter uses three frozen world models per memory. The tuned sampled gradient uses 30 passes and the same 16 paths per pass. The ratio divides actor forecasts by tuned forecasts. These counts exclude development runs. Elapsed fit time excludes data loading and evaluation. Hardware and throughput differ.

| Task | Seed | Decisions | Requests | Forecasts | Tuned forecasts | Ratio | Seconds | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Motion after occlusion | 17 | 1,001,280 | 49,152 | 43,831 | 54,828 | 79.9% | 180.7 | 2395.7 |
| Motion after occlusion | 29 | 1,001,280 | 49,152 | 43,807 | 57,265 | 76.5% | 31.5 | 2390.3 |
| Motion after occlusion | 43 | 1,001,280 | 49,152 | 43,960 | 55,520 | 79.2% | 29.6 | 2429.9 |
| PushT, clean | 17 | 6,642,864 | 6,642,864 | 5,572,130 | 12,188,043 | 45.7% | 130.9 | 1423.5 |
| PushT, clean | 29 | 6,642,864 | 6,642,864 | 5,568,874 | 14,562,836 | 38.2% | 417.9 | 1487.3 |
| PushT, clean | 43 | 6,642,864 | 6,642,864 | 5,561,906 | 14,407,439 | 38.6% | 340.9 | 1452.8 |
| PushT, distractors | 17 | 6,642,864 | 6,642,864 | 5,575,352 | 5,937,052 | 93.9% | 144.7 | 1455.2 |
| PushT, distractors | 29 | 6,642,864 | 6,642,864 | 5,572,814 | 5,966,655 | 93.4% | 141.9 | 1449.1 |
| PushT, distractors | 43 | 6,642,864 | 6,642,864 | 5,572,107 | 5,889,745 | 94.6% | 140.9 | 1452.9 |
| Cued turn, preliminary validation | 17 | 1,130,496 | 49,152 | 44,013 | 53,950 | 81.6% | 12.8 | 2121.5 |
| Cued turn, preliminary validation | 29 | 1,130,496 | 49,152 | 43,941 | 50,129 | 87.7% | 17.8 | 2124.9 |
| Cued turn, preliminary validation | 43 | 1,130,496 | 49,152 | 43,943 | 52,193 | 84.2% | 11.5 | 2125.1 |
