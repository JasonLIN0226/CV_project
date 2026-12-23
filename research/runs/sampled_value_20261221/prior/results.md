# Sampled backward actor-critic initialized from a learned selector

Each fit uses the [FetchSlide configuration](../kernel/selection.json) and a frozen world model. This [exploratory comparison](protocol.md) starts from the [tuned policy gradient](../../unified_tuning_20261220/results.md) and adds three backward passes. At deployment the actor adds one eighth of the frozen network logits to the fitted residual logits. The [direct transfer](../transfer/results.md) starts with uniform logits. The comparison with initialization combines extra compute and a different update. It cannot identify the effect of the update at equal cost. The weights are trained separately. See [modified FetchSlide](physical/results.md) for robot outcomes.

Each difference subtracts the comparator from the actor on the same evaluation examples. We average siblings and fixed seeds within each independent scene or family and resample these units jointly 20,000 times with seed 190920. Rates are percentages and their changes are percentage points. Only pointwise 95% intervals that exclude zero support an advantage or disadvantage. These splits have been inspected previously. Intervals omit selection, seed uncertainty and multiplicity.

The main measure is greedy MSE. Cued turn also reports route accuracy. PushT weights the last query and the mean of earlier queries equally. Stochastic loss averages 16 sampled paths. The two Gate test lengths share the same fitted checkpoints. Validation uses different scenes.

Comparisons hold evaluation examples fixed. Training costs, initializations and features can differ. Synthetic memory uses learned tokens and full-prefix methods access extra history. A separately trained empty archive changes the predictor. Privileged references can use annotations or realized outcomes. Supervised start in PushT means terminal supervision unless mixed is specified.

## At a glance

The best observed learned frame selector is selected separately for each row from the listed learned policies, including earlier methods from this project. Its interval is descriptive. The detailed tables also include simple rules, compression and extra-history controls.

| Task | Metric | Actor | Best learned selector | Score | Actor minus selector [95% CI] |
|---|---|---:|---|---:|---:|
| Cued turn, 25 frames | Greedy loss | 0.111717 | Local deletion labels | 0.100091 | +0.011626 [+0.007464, +0.016005] |
| Cued turn, 25 frames | Route accuracy | 87.37 | Local deletion labels | 88.80 | -1.43 [-4.04, +1.43] |
| Cued turn, 41 frames | Greedy loss | 0.119350 | Local deletion labels | 0.101116 | +0.018234 [+0.012371, +0.025065] |
| Cued turn, 41 frames | Route accuracy | 86.98 | Local deletion labels | 94.53 | -7.55 [-10.68, -4.56] |
| Motion after occlusion | Greedy loss | 0.006397 | Terminal, reservoir continuation | 0.006387 | +0.000010 [-0.000028, +0.000059] |
| PushT, clean | Greedy loss | 0.397417 | Cached sampled gradient, mixed start | 0.391243 | +0.006174 [+0.003618, +0.008801] |
| PushT, distractors | Greedy loss | 0.519155 | Exact gradient, mixed start | 0.518316 | +0.000839 [+0.000429, +0.001252] |

## Cued turn, 25 eligible frames

64 independent units and 128 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.111717 [0.105380, 0.118151] | 0.114725 | 0.107886 | 0.112538 |
| Stochastic loss | 0.111153 [0.105260, 0.117173] | 0.113190 | 0.108477 | 0.111791 |
| Route accuracy | 87.37 [81.51, 92.58] | 86.72 | 89.45 | 85.94 |
| Route +3 | 87.50 [81.51, 92.71] | 85.16 | 90.62 | 86.72 |
| Route +6 | 87.24 [81.25, 92.45] | 88.28 | 88.28 | 85.16 |
| Cue retained | 96.88 [94.00, 99.22] | 96.09 | 98.44 | 96.09 |
| MSE +3 | 0.110818 [0.104154, 0.117586] | 0.114324 | 0.107393 | 0.110737 |
| MSE +6 | 0.112615 [0.106350, 0.119028] | 0.115127 | 0.108379 | 0.114340 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (372 combinations), route accuracy 88.84.
- Cue missed (12 combinations), route accuracy 41.67.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.111123 | +0.000594 [-0.002378, +0.003330] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.111733 | -0.000017 [-0.000046, +0.000000] | inconclusive |
| Previous policy | Direct transfer | 0.120763 | -0.009046 [-0.014833, -0.003144] | better |
| Frame selector | Local deletion labels | 0.100091 | +0.011626 [+0.007464, +0.016005] | worse |
| Frame selector | Future similarity | 0.121769 | -0.010052 [-0.016224, -0.003654] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 0.099229 | +0.012487 [+0.007897, +0.017194] | worse |
| Full-prefix access | Full history | 0.102847 | +0.008870 [+0.004923, +0.012919] | worse |
| Input control | Recent frames only | 0.121996 | -0.010279 [-0.015987, -0.004211] | better |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 88.54 | -1.17 [-3.13, +0.91] | inconclusive |
| Previous policy | Tuned sampled gradient | 87.37 | +0.00 [+0.00, +0.00] | inconclusive |
| Previous policy | Direct transfer | 59.64 | +27.73 [+21.48, +33.59] | better |
| Frame selector | Local deletion labels | 88.80 | -1.43 [-4.04, +1.43] | inconclusive |
| Frame selector | Future similarity | 54.69 | +32.68 [+26.69, +38.15] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 83.18 | +4.19 [+1.05, +7.14] | better |
| Full-prefix access | Full history | 88.93 | -1.56 [-4.56, +1.56] | inconclusive |
| Input control | Recent frames only | 50.00 | +37.37 [+31.51, +42.58] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 98.18 | -1.30 [-3.91, +1.30] | inconclusive |
| Previous policy | Tuned sampled gradient | 96.88 | +0.00 [+0.00, +0.00] | inconclusive |
| Previous policy | Direct transfer | 19.01 | +77.86 [+69.27, +85.94] | better |
| Frame selector | Local deletion labels | 100.00 | -3.12 [-6.00, -0.78] | worse |
| Frame selector | Future similarity | 10.94 | +85.94 [+79.43, +91.93] | better |

## Cued turn, 41 eligible frames

64 independent units and 128 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.119350 [0.112136, 0.126819] | 0.116615 | 0.122509 | 0.118924 |
| Stochastic loss | 0.117418 [0.111294, 0.123616] | 0.113702 | 0.120677 | 0.117875 |
| Route accuracy | 86.98 [82.68, 91.02] | 88.28 | 86.72 | 85.94 |
| Route +3 | 87.50 [83.07, 91.67] | 89.06 | 86.72 | 86.72 |
| Route +6 | 86.46 [82.29, 90.62] | 87.50 | 86.72 | 85.16 |
| Cue retained | 90.89 [85.16, 95.83] | 93.75 | 87.50 | 91.41 |
| MSE +3 | 0.117085 [0.110439, 0.123858] | 0.114197 | 0.120457 | 0.116602 |
| MSE +6 | 0.121614 [0.113583, 0.130071] | 0.119033 | 0.124562 | 0.121246 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (349 combinations), route accuracy 90.40.
- Cue missed (35 combinations), route accuracy 52.86.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.119248 | +0.000101 [-0.000364, +0.000556] | inconclusive |
| Previous policy | Original sampled gradient | 0.122347 | -0.002998 [-0.007228, +0.000940] | inconclusive |
| Previous policy | Direct transfer | 0.131075 | -0.011726 [-0.018307, -0.004549] | better |
| Frame selector | Local deletion labels | 0.101116 | +0.018234 [+0.012371, +0.025065] | worse |
| Frame selector | Future similarity | 0.129087 | -0.009737 [-0.016307, -0.002462] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 0.102054 | +0.017296 [+0.011234, +0.024148] | worse |
| Full-prefix access | Full history | 0.101709 | +0.017641 [+0.011717, +0.024433] | worse |
| Input control | Recent frames only | 0.127428 | -0.008079 [-0.014572, -0.000864] | better |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 87.11 | -0.13 [-2.34, +1.95] | inconclusive |
| Previous policy | Tuned sampled gradient | 86.98 | +0.00 [+0.00, +0.00] | inconclusive |
| Previous policy | Direct transfer | 51.43 | +35.55 [+30.99, +39.71] | better |
| Frame selector | Local deletion labels | 94.53 | -7.55 [-10.68, -4.56] | worse |
| Frame selector | Future similarity | 52.47 | +34.51 [+29.95, +38.67] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 86.20 | +0.78 [-2.84, +4.22] | inconclusive |
| Full-prefix access | Full history | 93.36 | -6.38 [-9.64, -3.52] | worse |
| Input control | Recent frames only | 50.00 | +36.98 [+32.68, +41.02] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 93.49 | -2.60 [-6.25, +0.52] | inconclusive |
| Previous policy | Tuned sampled gradient | 90.89 | +0.00 [-0.78, +0.78] | inconclusive |
| Previous policy | Direct transfer | 3.65 | +87.24 [+80.47, +92.97] | better |
| Frame selector | Local deletion labels | 100.00 | -9.11 [-14.84, -4.17] | worse |
| Frame selector | Future similarity | 4.95 | +85.94 [+79.43, +91.93] | better |

## Motion after occlusion

512 independent units and 1024 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.006397 [0.005823, 0.006997] | 0.006397 | 0.006397 | 0.006397 |
| Stochastic loss | 0.010218 [0.009673, 0.010781] | 0.009887 | 0.010946 | 0.009821 |
| Both cues retained | 98.96 [98.18, 99.61] | 99.22 | 99.22 | 98.44 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (3,040 combinations), greedy loss 0.006401.
- Cue missed (32 combinations), greedy loss 0.005999.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.006394 | +0.000002 [-0.000001, +0.000006] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.006395 | +0.000002 [-0.000002, +0.000007] | inconclusive |
| Previous policy | Direct transfer | 0.014986 | -0.008589 [-0.009265, -0.007930] | better |
| Frame selector | Terminal, reservoir continuation | 0.006387 | +0.000010 [-0.000028, +0.000059] | inconclusive |
| Frame selector | Mixed, reservoir continuation | 0.006441 | -0.000044 [-0.000131, +0.000030] | inconclusive |
| Frame selector | Full-forecast imitation | 0.006464 | -0.000067 [-0.000128, -0.000020] | better |
| Frame selector | Exact policy gradient | 0.006518 | -0.000122 [-0.000223, -0.000044] | better |
| Frame selector | Mixed, learned continuation | 0.006653 | -0.000256 [-0.000454, -0.000096] | better |
| Frame selector | PaFu-KV, matched training scenes | 0.010796 | -0.004399 [-0.004888, -0.003930] | better |
| Rule | Salience threshold | 0.006378 | +0.000018 [-0.000007, +0.000063] | inconclusive |
| Rule | Attention | 0.010799 | -0.004402 [-0.005064, -0.003771] | better |
| Full-prefix access | Full history | 0.006238 | +0.000159 [-0.000031, +0.000339] | inconclusive |
| Privileged reference | Hindsight pair | 0.002668 | +0.003729 [+0.003315, +0.004157] | worse |
| Privileged reference | Annotated cue pair | 0.006388 | +0.000008 [-0.000036, +0.000062] | inconclusive |

### Both cues retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 98.96 | +0.00 [-0.16, +0.16] | inconclusive |
| Previous policy | Tuned sampled gradient | 98.83 | +0.13 [+0.00, +0.29] | inconclusive |
| Previous policy | Direct transfer | 17.06 | +81.90 [+79.39, +84.31] | better |
| Frame selector | Mixed, reservoir continuation | 99.25 | -0.29 [-0.98, +0.39] | inconclusive |
| Frame selector | Terminal, reservoir continuation | 99.15 | -0.20 [-0.81, +0.33] | inconclusive |
| Frame selector | Exact policy gradient | 96.13 | +2.83 [+1.89, +3.84] | better |
| Frame selector | Mixed, learned continuation | 94.66 | +4.30 [+2.86, +5.83] | better |
| Frame selector | Full-forecast imitation | 94.60 | +4.36 [+2.73, +6.15] | better |
| Frame selector | PaFu-KV, matched training scenes | 25.42 | +73.54 [+70.64, +76.34] | better |

## PushT, clean

32 independent units and 96 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.397417 [0.375837, 0.421121] | 0.399616 | 0.398399 | 0.394235 |
| Stochastic loss | 0.397583 [0.375975, 0.421282] | 0.399739 | 0.397960 | 0.395049 |
| Final MSE | 0.621189 [0.580520, 0.665366] | 0.625358 | 0.622731 | 0.615478 |
| Earlier MSE | 0.173644 [0.165887, 0.182361] | 0.173873 | 0.174067 | 0.172992 |
| Final MSE +6 | 0.422733 [0.372706, 0.480030] | 0.425922 | 0.420307 | 0.421972 |
| Final MSE +12 | 0.819644 [0.754161, 0.891784] | 0.824795 | 0.825154 | 0.808984 |

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.397582 | -0.000165 [-0.001935, +0.001636] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.397646 | -0.000229 [-0.000743, +0.000141] | inconclusive |
| Previous policy | Direct transfer | 0.406076 | -0.008659 [-0.012393, -0.005091] | better |
| Frame selector | Cached sampled gradient, mixed start | 0.391243 | +0.006174 [+0.003618, +0.008801] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.391547 | +0.005869 [+0.003441, +0.008490] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.391853 | +0.005563 [+0.003352, +0.007951] | worse |
| Frame selector | Exact gradient, supervised start | 0.392753 | +0.004664 [+0.002178, +0.007406] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.392931 | +0.004486 [+0.001900, +0.007088] | worse |
| Frame selector | Full-forecast imitation, random start | 0.393040 | +0.004377 [+0.001896, +0.006787] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.393232 | +0.004185 [+0.002293, +0.006225] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.393316 | +0.004100 [+0.001972, +0.006447] | worse |
| Frame selector | Exact gradient, mixed start | 0.393534 | +0.003882 [+0.001578, +0.006081] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.393618 | +0.003799 [+0.001443, +0.006147] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.393797 | +0.003620 [+0.001798, +0.005598] | worse |
| Frame selector | Cached sampled gradient, random start | 0.395850 | +0.001566 [+0.000351, +0.002885] | worse |
| Frame selector | Supervision only, mixed start | 0.395969 | +0.001447 [-0.001024, +0.003872] | inconclusive |
| Frame selector | Continued supervision, mixed start | 0.397163 | +0.000254 [-0.002384, +0.002880] | inconclusive |
| Frame selector | Supervision only, terminal start | 0.397312 | +0.000104 [-0.002527, +0.002665] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.397796 | -0.000380 [-0.003102, +0.002387] | inconclusive |
| Frame selector | Exact gradient, random start | 0.398104 | -0.000687 [-0.002552, +0.001202] | inconclusive |
| Frame selector | Continued supervision, mixed start, final loss | 0.398215 | -0.000798 [-0.003526, +0.001755] | inconclusive |
| Frame selector | Exact gradient, random start, final loss | 0.398225 | -0.000809 [-0.003332, +0.001583] | inconclusive |
| Frame selector | Continued supervision | 0.398448 | -0.001031 [-0.003193, +0.001048] | inconclusive |
| Frame selector | Continued supervision, terminal start, final loss | 0.398580 | -0.001163 [-0.003466, +0.001257] | inconclusive |
| Frame selector | Auxiliary attention | 0.405397 | -0.007980 [-0.010883, -0.005347] | better |
| Frame selector | PaFu-KV rescoring | 0.405584 | -0.008168 [-0.010501, -0.005857] | better |
| Frame selector | SPACE, last command | 0.405794 | -0.008377 [-0.011214, -0.005573] | better |
| Frame selector | SPACE, short | 0.405949 | -0.008532 [-0.011435, -0.005721] | better |
| Frame selector | SPACE, reservoir continuation | 0.406016 | -0.008600 [-0.011508, -0.005813] | better |
| Frame selector | SPACE, code settings | 0.406045 | -0.008628 [-0.011457, -0.005905] | better |
| Frame selector | Auxiliary attention, all queries | 0.406860 | -0.009443 [-0.012004, -0.007069] | better |
| Frame selector | FrameMorrow online, I-JEPA | 0.407126 | -0.009709 [-0.013488, -0.006228] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.407330 | -0.009913 [-0.013333, -0.006677] | better |
| Frame selector | PaFu-KV write once, all queries | 0.407559 | -0.010142 [-0.012477, -0.007991] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.407559 | -0.010142 [-0.012445, -0.008013] | better |
| Frame selector | PaFu-KV write once | 0.407578 | -0.010161 [-0.012494, -0.008017] | better |
| Rule | Visual diversity | 0.396505 | +0.000912 [-0.000952, +0.002968] | inconclusive |
| Rule | Maximum distance | 0.396820 | +0.000596 [-0.001203, +0.002280] | inconclusive |
| Rule | SPACE reservoir control | 0.405949 | -0.008532 [-0.011435, -0.005721] | better |
| Rule | Prediction surprise | 0.406351 | -0.008934 [-0.012792, -0.005377] | better |
| Rule | FIFO | 0.406490 | -0.009074 [-0.012402, -0.005962] | better |
| Rule | Uniform reservoir | 0.406633 | -0.009216 [-0.012586, -0.005995] | better |
| Rule | WEAVER sparse | 0.406667 | -0.009250 [-0.012749, -0.005994] | better |
| Rule | Temporal buckets | 0.408232 | -0.010815 [-0.014769, -0.006978] | better |
| Rule | First and last | 0.408232 | -0.010815 [-0.014769, -0.006978] | better |
| Rule | First two | 0.408606 | -0.011189 [-0.015187, -0.007276] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.399868 | -0.002452 [-0.005290, +0.000300] | inconclusive |
| Full-prefix access | Full history | 0.328649 | +0.068768 [+0.047758, +0.089148] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.335418 | +0.061998 [+0.043341, +0.080220] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.407460 | -0.010044 [-0.014047, -0.006414] | better |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.407922 | -0.010505 [-0.014236, -0.007034] | better |
| Input control | Separately trained empty archive | 0.396262 | +0.001155 [-0.001714, +0.003850] | inconclusive |
| Input control | Masked archive | 0.404921 | -0.007504 [-0.010210, -0.004948] | better |
| Input control | Recent frames only | 0.413148 | -0.015731 [-0.018653, -0.012950] | better |
| Privileged reference | Hindsight pair | 0.376618 | +0.020799 [+0.017037, +0.024859] | worse |
| Privileged reference | Hindsight path | 0.377444 | +0.019972 [+0.016246, +0.023997] | worse |

### Earlier MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.173645 | -0.000001 [-0.000137, +0.000135] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.173673 | -0.000028 [-0.000050, -0.000007] | better |
| Previous policy | Direct transfer | 0.173692 | -0.000047 [-0.000411, +0.000279] | inconclusive |
| Frame selector | Exact gradient, supervised start | 0.173134 | +0.000510 [+0.000304, +0.000734] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.173201 | +0.000443 [+0.000262, +0.000634] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.173202 | +0.000442 [+0.000239, +0.000656] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.173211 | +0.000433 [+0.000236, +0.000638] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.173230 | +0.000415 [+0.000245, +0.000604] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.173231 | +0.000413 [+0.000215, +0.000621] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.173273 | +0.000372 [+0.000211, +0.000536] | worse |
| Frame selector | Supervision only, mixed start | 0.173292 | +0.000352 [+0.000150, +0.000562] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.173318 | +0.000326 [+0.000156, +0.000495] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.173328 | +0.000316 [+0.000144, +0.000491] | worse |
| Frame selector | Full-forecast imitation, random start | 0.173342 | +0.000302 [+0.000109, +0.000494] | worse |
| Frame selector | Exact gradient, mixed start | 0.173364 | +0.000280 [+0.000032, +0.000523] | worse |
| Frame selector | Supervision only, terminal start | 0.173369 | +0.000275 [+0.000034, +0.000515] | worse |
| Frame selector | Continued supervision | 0.173384 | +0.000261 [+0.000013, +0.000512] | worse |
| Frame selector | Continued supervision, mixed start | 0.173406 | +0.000239 [+0.000022, +0.000462] | worse |
| Frame selector | Continued supervision, terminal start, final loss | 0.173416 | +0.000228 [-0.000023, +0.000482] | inconclusive |
| Frame selector | Continued supervision, mixed start, final loss | 0.173425 | +0.000219 [-0.000002, +0.000448] | inconclusive |
| Frame selector | Cached sampled gradient, random start | 0.173477 | +0.000167 [+0.000056, +0.000274] | worse |
| Frame selector | SPACE, last command | 0.173557 | +0.000088 [-0.000245, +0.000382] | inconclusive |
| Frame selector | SPACE, reservoir continuation | 0.173604 | +0.000040 [-0.000290, +0.000334] | inconclusive |
| Frame selector | SPACE, code settings | 0.173605 | +0.000039 [-0.000290, +0.000333] | inconclusive |
| Frame selector | SPACE, short | 0.173605 | +0.000039 [-0.000289, +0.000333] | inconclusive |
| Frame selector | Exact gradient, random start | 0.173640 | +0.000005 [-0.000211, +0.000222] | inconclusive |
| Frame selector | FrameMorrow online, DINOv2 | 0.173648 | -0.000003 [-0.000416, +0.000369] | inconclusive |
| Frame selector | FrameMorrow online, I-JEPA | 0.173652 | -0.000008 [-0.000395, +0.000357] | inconclusive |
| Frame selector | Exact gradient, random start, final loss | 0.173718 | -0.000073 [-0.000215, +0.000067] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.173747 | -0.000102 [-0.000266, +0.000058] | inconclusive |
| Frame selector | Auxiliary attention | 0.174602 | -0.000957 [-0.001229, -0.000705] | better |
| Frame selector | PaFu-KV rescoring | 0.174739 | -0.001094 [-0.001383, -0.000825] | better |
| Frame selector | Auxiliary attention, all queries | 0.174935 | -0.001291 [-0.001573, -0.001042] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.175011 | -0.001366 [-0.001627, -0.001132] | better |
| Frame selector | PaFu-KV write once, all queries | 0.175034 | -0.001389 [-0.001653, -0.001151] | better |
| Frame selector | PaFu-KV write once | 0.175035 | -0.001390 [-0.001657, -0.001146] | better |
| Rule | Prediction surprise | 0.173554 | +0.000090 [-0.000243, +0.000409] | inconclusive |
| Rule | Visual diversity | 0.173600 | +0.000044 [-0.000115, +0.000198] | inconclusive |
| Rule | SPACE reservoir control | 0.173605 | +0.000039 [-0.000289, +0.000333] | inconclusive |
| Rule | Maximum distance | 0.173638 | +0.000007 [-0.000148, +0.000154] | inconclusive |
| Rule | WEAVER sparse | 0.173647 | -0.000003 [-0.000375, +0.000339] | inconclusive |
| Rule | FIFO | 0.173704 | -0.000060 [-0.000419, +0.000267] | inconclusive |
| Rule | Uniform reservoir | 0.173711 | -0.000067 [-0.000462, +0.000278] | inconclusive |
| Rule | First and last | 0.173723 | -0.000078 [-0.000675, +0.000403] | inconclusive |
| Rule | Temporal buckets | 0.173723 | -0.000078 [-0.000675, +0.000403] | inconclusive |
| Rule | First two | 0.173793 | -0.000149 [-0.000733, +0.000311] | inconclusive |
| Synthetic memory | Compress to Remember, recurrent | 0.172925 | +0.000719 [+0.000455, +0.000993] | worse |
| Full-prefix access | Full history | 0.167716 | +0.005928 [+0.003705, +0.008107] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.168852 | +0.004792 [+0.002938, +0.006654] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.173675 | -0.000031 [-0.000468, +0.000357] | inconclusive |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.173724 | -0.000080 [-0.000501, +0.000305] | inconclusive |
| Input control | Separately trained empty archive | 0.171443 | +0.002202 [+0.001380, +0.002950] | worse |
| Input control | Masked archive | 0.173499 | +0.000145 [-0.000049, +0.000355] | inconclusive |
| Input control | Recent frames only | 0.178443 | -0.004798 [-0.005403, -0.004193] | better |
| Privileged reference | Hindsight pair | 0.170586 | +0.003058 [+0.002748, +0.003400] | worse |
| Privileged reference | Hindsight path | 0.172218 | +0.001426 [+0.001177, +0.001691] | worse |

### Final MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.621518 | -0.000329 [-0.003812, +0.003184] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.621619 | -0.000430 [-0.001458, +0.000302] | inconclusive |
| Previous policy | Direct transfer | 0.638460 | -0.017271 [-0.024603, -0.010274] | better |
| Frame selector | Cached sampled gradient, mixed start | 0.609274 | +0.011915 [+0.006951, +0.017021] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.609865 | +0.011324 [+0.006596, +0.016411] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.610505 | +0.010684 [+0.006387, +0.015341] | worse |
| Frame selector | Exact gradient, supervised start | 0.612371 | +0.008818 [+0.003936, +0.014158] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.612659 | +0.008530 [+0.003512, +0.013553] | worse |
| Frame selector | Full-forecast imitation, random start | 0.612737 | +0.008452 [+0.003624, +0.013172] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.613191 | +0.007998 [+0.004310, +0.011965] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.613402 | +0.007787 [+0.003674, +0.012341] | worse |
| Frame selector | Exact gradient, mixed start | 0.613705 | +0.007484 [+0.003035, +0.011764] | worse |
| Frame selector | Exact gradient, terminal start, final loss | 0.613917 | +0.007272 [+0.002641, +0.011893] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.614265 | +0.006924 [+0.003395, +0.010754] | worse |
| Frame selector | Cached sampled gradient, random start | 0.618223 | +0.002966 [+0.000584, +0.005564] | worse |
| Frame selector | Supervision only, mixed start | 0.618647 | +0.002542 [-0.002239, +0.007238] | inconclusive |
| Frame selector | Continued supervision, mixed start | 0.620920 | +0.000269 [-0.004834, +0.005364] | inconclusive |
| Frame selector | Supervision only, terminal start | 0.621255 | -0.000066 [-0.005163, +0.004888] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.621846 | -0.000657 [-0.006010, +0.004783] | inconclusive |
| Frame selector | Exact gradient, random start | 0.622568 | -0.001379 [-0.004963, +0.002273] | inconclusive |
| Frame selector | Exact gradient, random start, final loss | 0.622733 | -0.001544 [-0.006532, +0.003177] | inconclusive |
| Frame selector | Continued supervision, mixed start, final loss | 0.623004 | -0.001815 [-0.007131, +0.003140] | inconclusive |
| Frame selector | Continued supervision | 0.623512 | -0.002323 [-0.006487, +0.001682] | inconclusive |
| Frame selector | Continued supervision, terminal start, final loss | 0.623744 | -0.002555 [-0.006994, +0.002093] | inconclusive |
| Frame selector | Auxiliary attention | 0.636191 | -0.015003 [-0.020598, -0.009934] | better |
| Frame selector | PaFu-KV rescoring | 0.636430 | -0.015241 [-0.019696, -0.010832] | better |
| Frame selector | SPACE, last command | 0.638031 | -0.016842 [-0.022418, -0.011337] | better |
| Frame selector | SPACE, short | 0.638292 | -0.017103 [-0.022778, -0.011604] | better |
| Frame selector | SPACE, reservoir continuation | 0.638429 | -0.017240 [-0.022901, -0.011793] | better |
| Frame selector | SPACE, code settings | 0.638484 | -0.017296 [-0.022843, -0.011967] | better |
| Frame selector | Auxiliary attention, all queries | 0.638785 | -0.017596 [-0.022528, -0.013035] | better |
| Frame selector | PaFu-KV write once, all queries | 0.640084 | -0.018895 [-0.023380, -0.014773] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.640107 | -0.018918 [-0.023360, -0.014819] | better |
| Frame selector | PaFu-KV write once | 0.640122 | -0.018933 [-0.023417, -0.014825] | better |
| Frame selector | FrameMorrow online, I-JEPA | 0.640599 | -0.019410 [-0.026790, -0.012594] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.641013 | -0.019824 [-0.026476, -0.013510] | better |
| Rule | Visual diversity | 0.619409 | +0.001780 [-0.001867, +0.005833] | inconclusive |
| Rule | Maximum distance | 0.620003 | +0.001186 [-0.002329, +0.004481] | inconclusive |
| Rule | SPACE reservoir control | 0.638292 | -0.017103 [-0.022778, -0.011604] | better |
| Rule | Prediction surprise | 0.639148 | -0.017959 [-0.025513, -0.011025] | better |
| Rule | FIFO | 0.639276 | -0.018088 [-0.024594, -0.012010] | better |
| Rule | Uniform reservoir | 0.639555 | -0.018366 [-0.024917, -0.012128] | better |
| Rule | WEAVER sparse | 0.639687 | -0.018498 [-0.025348, -0.012184] | better |
| Rule | Temporal buckets | 0.642740 | -0.021552 [-0.029237, -0.014155] | better |
| Rule | First and last | 0.642740 | -0.021552 [-0.029237, -0.014155] | better |
| Rule | First two | 0.643418 | -0.022229 [-0.030002, -0.014651] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.626811 | -0.005622 [-0.011271, -0.000175] | better |
| Full-prefix access | Full history | 0.489582 | +0.131607 [+0.091214, +0.170592] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.501984 | +0.119204 [+0.083377, +0.154234] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.641245 | -0.020056 [-0.027908, -0.012973] | better |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.642119 | -0.020930 [-0.028242, -0.014133] | better |
| Input control | Separately trained empty archive | 0.621081 | +0.000108 [-0.005724, +0.005623] | inconclusive |
| Input control | Masked archive | 0.636342 | -0.015153 [-0.020461, -0.010155] | better |
| Input control | Recent frames only | 0.647853 | -0.026664 [-0.032448, -0.021122] | better |
| Privileged reference | Hindsight pair | 0.582649 | +0.038540 [+0.031220, +0.046460] | worse |
| Privileged reference | Hindsight path | 0.582670 | +0.038519 [+0.031200, +0.046440] | worse |

## PushT, distractors

32 independent units and 96 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.519155 [0.495413, 0.544464] | 0.521387 | 0.517199 | 0.518879 |
| Stochastic loss | 0.519151 [0.495374, 0.544472] | 0.521297 | 0.517180 | 0.518977 |
| Final MSE | 0.566178 [0.527388, 0.607211] | 0.567824 | 0.563656 | 0.567054 |
| Earlier MSE | 0.472132 [0.456804, 0.488722] | 0.474950 | 0.470742 | 0.470705 |
| Final MSE +6 | 0.393570 [0.344700, 0.451138] | 0.394787 | 0.391872 | 0.394052 |
| Final MSE +12 | 0.738785 [0.675924, 0.805207] | 0.740862 | 0.735439 | 0.740056 |

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.519109 | +0.000047 [+0.000001, +0.000110] | worse |
| Previous policy | Original sampled gradient | 0.519241 | -0.000086 [-0.000388, +0.000213] | inconclusive |
| Previous policy | Direct transfer | 0.521762 | -0.002607 [-0.003173, -0.002082] | better |
| Frame selector | Exact gradient, mixed start | 0.518316 | +0.000839 [+0.000429, +0.001252] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.518436 | +0.000719 [+0.000236, +0.001208] | worse |
| Frame selector | Supervision only, mixed start | 0.518436 | +0.000719 [+0.000265, +0.001166] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.518464 | +0.000691 [+0.000299, +0.001078] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.518488 | +0.000667 [+0.000213, +0.001151] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.518551 | +0.000604 [+0.000200, +0.001011] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.518666 | +0.000489 [+0.000122, +0.000862] | worse |
| Frame selector | Exact gradient, supervised start | 0.518682 | +0.000473 [+0.000006, +0.000953] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.518773 | +0.000382 [-0.000033, +0.000802] | inconclusive |
| Frame selector | Exact gradient, terminal start, final loss | 0.518790 | +0.000366 [-0.000008, +0.000748] | inconclusive |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.518791 | +0.000364 [-0.000019, +0.000766] | inconclusive |
| Frame selector | Continued supervision | 0.518921 | +0.000234 [-0.000097, +0.000575] | inconclusive |
| Frame selector | Continued supervision, mixed start | 0.518933 | +0.000222 [-0.000150, +0.000583] | inconclusive |
| Frame selector | Full-forecast imitation, random start | 0.519009 | +0.000146 [-0.000185, +0.000522] | inconclusive |
| Frame selector | Cached sampled gradient, random start | 0.519030 | +0.000125 [-0.000197, +0.000480] | inconclusive |
| Frame selector | Exact gradient, random start | 0.519067 | +0.000089 [-0.000221, +0.000400] | inconclusive |
| Frame selector | Supervision only, terminal start | 0.519227 | -0.000072 [-0.000549, +0.000409] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.519289 | -0.000134 [-0.000429, +0.000171] | inconclusive |
| Frame selector | Continued supervision, mixed start, final loss | 0.519558 | -0.000402 [-0.000919, +0.000105] | inconclusive |
| Frame selector | Exact gradient, random start, final loss | 0.519651 | -0.000495 [-0.000905, -0.000128] | better |
| Frame selector | Continued supervision, terminal start, final loss | 0.519715 | -0.000560 [-0.001057, -0.000098] | better |
| Frame selector | SPACE, code settings | 0.521296 | -0.002140 [-0.002645, -0.001680] | better |
| Frame selector | SPACE, short | 0.521304 | -0.002149 [-0.002652, -0.001691] | better |
| Frame selector | SPACE, reservoir continuation | 0.521305 | -0.002150 [-0.002653, -0.001692] | better |
| Frame selector | SPACE, last command | 0.521328 | -0.002173 [-0.002696, -0.001702] | better |
| Frame selector | Auxiliary attention, all queries | 0.522001 | -0.002845 [-0.003586, -0.002161] | better |
| Frame selector | FrameMorrow online, I-JEPA | 0.522004 | -0.002849 [-0.003612, -0.002119] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.522131 | -0.002975 [-0.003767, -0.002257] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.522178 | -0.003023 [-0.003765, -0.002318] | better |
| Frame selector | PaFu-KV rescoring | 0.522664 | -0.003508 [-0.004298, -0.002766] | better |
| Frame selector | Auxiliary attention | 0.522687 | -0.003531 [-0.004340, -0.002787] | better |
| Frame selector | PaFu-KV write once | 0.522925 | -0.003769 [-0.004587, -0.002986] | better |
| Frame selector | PaFu-KV write once, all queries | 0.522959 | -0.003804 [-0.004605, -0.003051] | better |
| Rule | First two | 0.519966 | -0.000811 [-0.001400, -0.000187] | better |
| Rule | Maximum distance | 0.520752 | -0.001597 [-0.002191, -0.001039] | better |
| Rule | First and last | 0.520754 | -0.001599 [-0.002211, -0.000989] | better |
| Rule | Temporal buckets | 0.520754 | -0.001599 [-0.002211, -0.000989] | better |
| Rule | Visual diversity | 0.521125 | -0.001969 [-0.002603, -0.001358] | better |
| Rule | Prediction surprise | 0.521247 | -0.002092 [-0.002735, -0.001478] | better |
| Rule | SPACE reservoir control | 0.521304 | -0.002149 [-0.002652, -0.001691] | better |
| Rule | Uniform reservoir | 0.521360 | -0.002205 [-0.002755, -0.001704] | better |
| Rule | FIFO | 0.522056 | -0.002901 [-0.003590, -0.002279] | better |
| Rule | WEAVER sparse | 0.522092 | -0.002937 [-0.003571, -0.002346] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.507508 | +0.011647 [+0.010094, +0.013323] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.504959 | +0.014196 [+0.012555, +0.016011] | worse |
| Full-prefix access | Full history | 0.505776 | +0.013379 [+0.011704, +0.015268] | worse |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.521652 | -0.002497 [-0.003225, -0.001814] | better |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.521723 | -0.002567 [-0.003193, -0.001965] | better |
| Input control | Separately trained empty archive | 0.510343 | +0.008812 [+0.007125, +0.010582] | worse |
| Input control | Masked archive | 0.515598 | +0.003557 [+0.002606, +0.004504] | worse |
| Input control | Recent frames only | 0.536695 | -0.017540 [-0.020110, -0.014970] | better |
| Privileged reference | Hindsight pair | 0.512702 | +0.006453 [+0.006041, +0.006881] | worse |
| Privileged reference | Hindsight path | 0.514819 | +0.004336 [+0.003943, +0.004740] | worse |

### Earlier MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Original sampled gradient | 0.471970 | +0.000163 [-0.000157, +0.000509] | inconclusive |
| Previous policy | Tuned sampled gradient | 0.472091 | +0.000041 [+0.000002, +0.000107] | worse |
| Previous policy | Direct transfer | 0.474986 | -0.002854 [-0.003419, -0.002296] | better |
| Frame selector | Exact gradient, mixed start | 0.471271 | +0.000862 [+0.000448, +0.001299] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.471284 | +0.000848 [+0.000360, +0.001363] | worse |
| Frame selector | Supervision only, mixed start | 0.471312 | +0.000820 [+0.000392, +0.001250] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.471376 | +0.000756 [+0.000312, +0.001179] | worse |
| Frame selector | Full-forecast imitation, supervised start | 0.471461 | +0.000671 [+0.000246, +0.001104] | worse |
| Frame selector | Exact gradient, supervised start | 0.471586 | +0.000547 [+0.000056, +0.001046] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.471627 | +0.000505 [+0.000104, +0.000939] | worse |
| Frame selector | Exact gradient, mixed start, final loss | 0.471644 | +0.000488 [+0.000047, +0.000942] | worse |
| Frame selector | Cached sampled gradient, supervised start | 0.471826 | +0.000306 [-0.000149, +0.000802] | inconclusive |
| Frame selector | Continued supervision | 0.471857 | +0.000275 [-0.000048, +0.000647] | inconclusive |
| Frame selector | Continued supervision, mixed start | 0.471917 | +0.000215 [-0.000129, +0.000572] | inconclusive |
| Frame selector | Cached sampled gradient, random start | 0.471944 | +0.000188 [-0.000162, +0.000574] | inconclusive |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.472013 | +0.000119 [-0.000328, +0.000636] | inconclusive |
| Frame selector | Exact gradient, terminal start, final loss | 0.472017 | +0.000116 [-0.000274, +0.000537] | inconclusive |
| Frame selector | Full-forecast imitation, random start | 0.472037 | +0.000096 [-0.000215, +0.000443] | inconclusive |
| Frame selector | Exact gradient, random start | 0.472062 | +0.000070 [-0.000191, +0.000345] | inconclusive |
| Frame selector | Supervision only, terminal start | 0.472444 | -0.000312 [-0.000755, +0.000130] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.472553 | -0.000421 [-0.000687, -0.000159] | better |
| Frame selector | Continued supervision, mixed start, final loss | 0.472620 | -0.000488 [-0.000935, -0.000053] | better |
| Frame selector | Continued supervision, terminal start, final loss | 0.472841 | -0.000708 [-0.001088, -0.000296] | better |
| Frame selector | Exact gradient, random start, final loss | 0.472867 | -0.000734 [-0.001055, -0.000417] | better |
| Frame selector | SPACE, short | 0.474506 | -0.002373 [-0.002788, -0.001970] | better |
| Frame selector | SPACE, reservoir continuation | 0.474508 | -0.002376 [-0.002791, -0.001972] | better |
| Frame selector | SPACE, code settings | 0.474509 | -0.002376 [-0.002789, -0.001976] | better |
| Frame selector | SPACE, last command | 0.474533 | -0.002400 [-0.002830, -0.001986] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.474844 | -0.002712 [-0.003341, -0.002097] | better |
| Frame selector | Auxiliary attention, all queries | 0.475066 | -0.002933 [-0.003565, -0.002337] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.475082 | -0.002950 [-0.003584, -0.002320] | better |
| Frame selector | FrameMorrow online, I-JEPA | 0.475135 | -0.003002 [-0.003654, -0.002354] | better |
| Frame selector | Auxiliary attention | 0.475790 | -0.003658 [-0.004346, -0.002972] | better |
| Frame selector | PaFu-KV rescoring | 0.475830 | -0.003698 [-0.004431, -0.002983] | better |
| Frame selector | PaFu-KV write once, all queries | 0.475951 | -0.003819 [-0.004603, -0.003084] | better |
| Frame selector | PaFu-KV write once | 0.476000 | -0.003867 [-0.004685, -0.003077] | better |
| Rule | First two | 0.473407 | -0.001274 [-0.001951, -0.000569] | better |
| Rule | Maximum distance | 0.473904 | -0.001771 [-0.002385, -0.001146] | better |
| Rule | Temporal buckets | 0.474073 | -0.001941 [-0.002587, -0.001324] | better |
| Rule | First and last | 0.474073 | -0.001941 [-0.002587, -0.001324] | better |
| Rule | Prediction surprise | 0.474193 | -0.002061 [-0.002664, -0.001484] | better |
| Rule | Visual diversity | 0.474322 | -0.002190 [-0.002885, -0.001519] | better |
| Rule | Uniform reservoir | 0.474424 | -0.002292 [-0.002743, -0.001850] | better |
| Rule | SPACE reservoir control | 0.474506 | -0.002373 [-0.002788, -0.001970] | better |
| Rule | FIFO | 0.475141 | -0.003008 [-0.003600, -0.002442] | better |
| Rule | WEAVER sparse | 0.475208 | -0.003075 [-0.003694, -0.002481] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.454665 | +0.017468 [+0.014990, +0.020145] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.450984 | +0.021148 [+0.018658, +0.023804] | worse |
| Full-prefix access | Full history | 0.453282 | +0.018851 [+0.016061, +0.021725] | worse |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.474723 | -0.002590 [-0.003153, -0.002004] | better |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.474901 | -0.002768 [-0.003386, -0.002174] | better |
| Input control | Separately trained empty archive | 0.462168 | +0.009964 [+0.007573, +0.012325] | worse |
| Input control | Masked archive | 0.468113 | +0.004020 [+0.002576, +0.005460] | worse |
| Input control | Recent frames only | 0.491201 | -0.019068 [-0.021455, -0.016683] | better |
| Privileged reference | Hindsight pair | 0.465050 | +0.007082 [+0.006528, +0.007651] | worse |
| Privileged reference | Hindsight path | 0.468638 | +0.003495 [+0.002960, +0.004068] | worse |

### Final MSE, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.566126 | +0.000052 [-0.000005, +0.000124] | inconclusive |
| Previous policy | Original sampled gradient | 0.566512 | -0.000334 [-0.000729, +0.000056] | inconclusive |
| Previous policy | Direct transfer | 0.568538 | -0.002360 [-0.003246, -0.001558] | better |
| Frame selector | Exact gradient, mixed start, final loss | 0.565332 | +0.000846 [+0.000267, +0.001462] | worse |
| Frame selector | Exact gradient, mixed start | 0.565362 | +0.000816 [+0.000235, +0.001383] | worse |
| Frame selector | Cached sampled gradient, mixed start | 0.565551 | +0.000626 [+0.000145, +0.001106] | worse |
| Frame selector | Supervision only, mixed start | 0.565560 | +0.000618 [-0.000015, +0.001246] | inconclusive |
| Frame selector | Exact gradient, terminal start, final loss | 0.565563 | +0.000615 [+0.000120, +0.001115] | worse |
| Frame selector | Full-forecast imitation, terminal start, final loss | 0.565570 | +0.000608 [+0.000193, +0.001046] | worse |
| Frame selector | Full-forecast imitation, mixed start | 0.565588 | +0.000590 [-0.000076, +0.001239] | inconclusive |
| Frame selector | Full-forecast imitation, supervised start | 0.565641 | +0.000537 [+0.000048, +0.001043] | worse |
| Frame selector | Full-forecast imitation, mixed start, final loss | 0.565704 | +0.000473 [-0.000020, +0.000958] | inconclusive |
| Frame selector | Cached sampled gradient, supervised start | 0.565719 | +0.000459 [-0.000040, +0.000944] | inconclusive |
| Frame selector | Exact gradient, supervised start | 0.565778 | +0.000400 [-0.000133, +0.000957] | inconclusive |
| Frame selector | Continued supervision, mixed start | 0.565949 | +0.000229 [-0.000348, +0.000781] | inconclusive |
| Frame selector | Full-forecast imitation, random start | 0.565982 | +0.000196 [-0.000230, +0.000662] | inconclusive |
| Frame selector | Continued supervision | 0.565986 | +0.000192 [-0.000289, +0.000682] | inconclusive |
| Frame selector | Supervision only, terminal start | 0.566011 | +0.000167 [-0.000444, +0.000795] | inconclusive |
| Frame selector | Full-forecast imitation, random start, final loss | 0.566025 | +0.000153 [-0.000275, +0.000596] | inconclusive |
| Frame selector | Exact gradient, random start | 0.566071 | +0.000107 [-0.000376, +0.000563] | inconclusive |
| Frame selector | Cached sampled gradient, random start | 0.566116 | +0.000062 [-0.000350, +0.000485] | inconclusive |
| Frame selector | Exact gradient, random start, final loss | 0.566434 | -0.000256 [-0.000881, +0.000292] | inconclusive |
| Frame selector | Continued supervision, mixed start, final loss | 0.566495 | -0.000317 [-0.001028, +0.000380] | inconclusive |
| Frame selector | Continued supervision, terminal start, final loss | 0.566589 | -0.000411 [-0.001180, +0.000283] | inconclusive |
| Frame selector | SPACE, code settings | 0.568082 | -0.001904 [-0.002708, -0.001207] | better |
| Frame selector | SPACE, reservoir continuation | 0.568102 | -0.001924 [-0.002723, -0.001230] | better |
| Frame selector | SPACE, short | 0.568102 | -0.001924 [-0.002724, -0.001231] | better |
| Frame selector | SPACE, last command | 0.568124 | -0.001946 [-0.002754, -0.001243] | better |
| Frame selector | FrameMorrow online, I-JEPA | 0.568874 | -0.002696 [-0.003768, -0.001727] | better |
| Frame selector | Auxiliary attention, all queries | 0.568935 | -0.002757 [-0.003790, -0.001830] | better |
| Frame selector | PaFu-KV rescoring, all queries | 0.569274 | -0.003096 [-0.004146, -0.002149] | better |
| Frame selector | FrameMorrow online, DINOv2 | 0.569417 | -0.003239 [-0.004376, -0.002204] | better |
| Frame selector | PaFu-KV rescoring | 0.569497 | -0.003319 [-0.004384, -0.002332] | better |
| Frame selector | Auxiliary attention | 0.569583 | -0.003405 [-0.004536, -0.002390] | better |
| Frame selector | PaFu-KV write once | 0.569849 | -0.003671 [-0.004731, -0.002677] | better |
| Frame selector | PaFu-KV write once, all queries | 0.569966 | -0.003788 [-0.004829, -0.002829] | better |
| Rule | First two | 0.566526 | -0.000348 [-0.001045, +0.000372] | inconclusive |
| Rule | First and last | 0.567435 | -0.001257 [-0.002003, -0.000483] | better |
| Rule | Temporal buckets | 0.567435 | -0.001257 [-0.002003, -0.000483] | better |
| Rule | Maximum distance | 0.567601 | -0.001423 [-0.002172, -0.000751] | better |
| Rule | Visual diversity | 0.567927 | -0.001749 [-0.002519, -0.001022] | better |
| Rule | SPACE reservoir control | 0.568102 | -0.001924 [-0.002724, -0.001231] | better |
| Rule | Uniform reservoir | 0.568295 | -0.002117 [-0.002932, -0.001395] | better |
| Rule | Prediction surprise | 0.568302 | -0.002124 [-0.002986, -0.001311] | better |
| Rule | FIFO | 0.568971 | -0.002793 [-0.003816, -0.001883] | better |
| Rule | WEAVER sparse | 0.568977 | -0.002799 [-0.003712, -0.001944] | better |
| Synthetic memory | Compress to Remember, recurrent | 0.560351 | +0.005827 [+0.004117, +0.007554] | worse |
| Full-prefix access | Full history | 0.558270 | +0.007908 [+0.005871, +0.009936] | worse |
| Full-prefix access | Compress to Remember, full prefix | 0.558934 | +0.007244 [+0.005361, +0.009147] | worse |
| Full-prefix access | FrameMorrow full prefix, I-JEPA | 0.568544 | -0.002366 [-0.003206, -0.001579] | better |
| Full-prefix access | FrameMorrow full prefix, DINOv2 | 0.568582 | -0.002404 [-0.003482, -0.001437] | better |
| Input control | Separately trained empty archive | 0.558518 | +0.007660 [+0.005505, +0.009862] | worse |
| Input control | Masked archive | 0.563083 | +0.003095 [+0.001925, +0.004235] | worse |
| Input control | Recent frames only | 0.582189 | -0.016011 [-0.020470, -0.011506] | better |
| Privileged reference | Hindsight pair | 0.560353 | +0.005825 [+0.005267, +0.006423] | worse |
| Privileged reference | Hindsight path | 0.561001 | +0.005177 [+0.004613, +0.005810] | worse |

## Cued turn, preliminary validation, 25 eligible frames

96 independent units and 192 videos per fit.

| Measure | Mean [95% CI] | Seed 17 | Seed 29 | Seed 43 |
|---|---:|---:|---:|---:|
| Greedy loss | 0.110741 [0.106311, 0.115493] | 0.106309 | 0.110976 | 0.114938 |
| Stochastic loss | 0.110370 [0.106488, 0.114591] | 0.105985 | 0.110730 | 0.114396 |
| Route accuracy | 91.06 [87.76, 94.01] | 91.67 | 90.89 | 90.62 |
| Route +3 | 90.97 [87.67, 93.92] | 91.67 | 90.10 | 91.15 |
| Route +6 | 91.15 [87.85, 94.10] | 91.67 | 91.67 | 90.10 |
| Cue retained | 98.09 [96.18, 99.65] | 97.40 | 97.92 | 98.96 |
| MSE +3 | 0.109828 [0.105673, 0.114252] | 0.105769 | 0.109760 | 0.113954 |
| MSE +6 | 0.111654 [0.106752, 0.116980] | 0.106848 | 0.112191 | 0.115922 |

Descriptive outcome by retained cue status across video–seed combinations. These subsets can differ in difficulty.

- Cue kept (565 combinations), route accuracy 91.95.
- Cue missed (11 combinations), route accuracy 45.45.

### Greedy loss, lower is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 0.110874 | -0.000134 [-0.000566, +0.000221] | inconclusive |
| Previous policy | Original sampled gradient | 0.112579 | -0.001838 [-0.004333, +0.000501] | inconclusive |
| Previous policy | Direct transfer | 0.121545 | -0.010804 [-0.015424, -0.005954] | better |
| Frame selector | Local deletion labels | 0.099337 | +0.011404 [+0.007981, +0.015064] | worse |
| Frame selector | Future similarity | 0.123316 | -0.012576 [-0.017213, -0.007528] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 0.098337 | +0.012404 [+0.008774, +0.016305] | worse |
| Full-prefix access | Full history | 0.102940 | +0.007801 [+0.004995, +0.010752] | worse |
| Input control | Recent frames only | 0.124967 | -0.014226 [-0.018208, -0.009903] | better |

### Route accuracy, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 90.80 | +0.26 [+0.00, +0.69] | inconclusive |
| Previous policy | Original sampled gradient | 90.36 | +0.69 [-0.87, +2.26] | inconclusive |
| Previous policy | Direct transfer | 62.07 | +28.99 [+24.31, +33.51] | better |
| Frame selector | Local deletion labels | 94.53 | -3.47 [-5.90, -1.13] | worse |
| Frame selector | Future similarity | 56.08 | +34.98 [+30.82, +38.98] | better |
| Synthetic memory | Recurrent compression, all 10 starts | 87.33 | +3.73 [+0.80, +6.53] | better |
| Full-prefix access | Full history | 93.84 | -2.78 [-4.95, -0.69] | worse |
| Input control | Recent frames only | 50.00 | +41.06 [+37.76, +44.01] | better |

### Cue retained, higher is better

| Scope | Comparator | Mean | Actor minus comparator [95% CI] | Actor result |
|---|---|---:|---:|---|
| Previous policy | Tuned sampled gradient | 97.57 | +0.52 [+0.00, +1.39] | inconclusive |
| Previous policy | Original sampled gradient | 96.70 | +1.39 [-0.35, +3.30] | inconclusive |
| Previous policy | Direct transfer | 24.83 | +73.26 [+65.28, +80.90] | better |
| Frame selector | Local deletion labels | 100.00 | -1.91 [-3.82, -0.35] | worse |
| Frame selector | Future similarity | 13.72 | +84.37 [+78.12, +89.93] | better |

## Modified FetchSlide

Greedy success was **65.56 [63.02, 68.01]%**. Each of the three new actors and the three direct fits reproduced every retained pair, command, role indicator and outcome from the probe stream on 8,192 inventories. This check reuses recorded outcomes. The paired 95% intervals resample 64 physical setups, preserving the 128 inventories per setup and three fits.

| Comparator | Success (%) | Actor minus comparator (pp) [95% CI] | Result |
|---|---:|---:|---|
| Direct transfer | 72.68 | -7.12 [-8.65, -5.57] | worse |
| Tuned sampled gradient | 45.26 | +20.30 [+18.40, +22.12] | better |
| Neural imitation, supervised start | 61.50 | +4.06 [+2.48, +5.63] | better |
| Fitted future regret | 73.73 | -8.17 [-9.96, -6.37] | worse |
| Arrival model | 75.32 | -9.75 [-11.38, -8.09] | worse |
| Peak rule | 76.12 | -10.56 [-12.83, -8.35] | worse |
| Full history | 92.79 | -27.22 [-29.47, -24.95] | worse |

## Training work including initialization

Each total includes 30 sampled policy-gradient passes plus three backward passes, each with 16 paths per episode. Each cell lists the incremental work of those three passes followed by the total over 33 passes. The forecast count merges repeated requests within a batch or pass. The motion adapter runs three world models per memory. Times add separately recorded fit times and exclude development runs, data preparation and evaluation. Hardware can differ. Static scalar counts include feature buffers, the fitted actor and its frozen initial network. Gate holdout uses the validation weights without retraining.

| Task | Seed | Decisions (extra / total) | Requests (extra / total) | Forecasts (extra / total) | Seconds (extra / total) | Static scalars (extra / total) |
|---|---:|---:|---:|---:|---:|---:|
| Motion after occlusion | 17 | 1,001,280 / 11,014,080 | 49,152 / 540,672 | 34,658 / 89,486 | 41.8 / 281.1 | 15,314 / 67,027 |
| Motion after occlusion | 29 | 1,001,280 / 11,014,080 | 49,152 / 540,672 | 34,807 / 92,072 | 37.3 / 251.7 | 15,314 / 67,027 |
| Motion after occlusion | 43 | 1,001,280 / 11,014,080 | 49,152 / 540,672 | 34,810 / 90,330 | 37.1 / 298.9 | 15,314 / 67,027 |
| PushT, clean | 17 | 6,642,864 / 73,071,504 | 6,642,864 / 73,071,504 | 4,456,019 / 16,644,062 | 205.9 / 2,579.1 | 144,082 / 260,179 |
| PushT, clean | 29 | 6,642,864 / 73,071,504 | 6,642,864 / 73,071,504 | 4,597,348 / 19,160,184 | 210.8 / 2,830.3 | 144,082 / 260,179 |
| PushT, clean | 43 | 6,642,864 / 73,071,504 | 6,642,864 / 73,071,504 | 4,716,553 / 19,123,992 | 749.4 / 3,579.3 | 144,082 / 260,179 |
| PushT, distractors | 17 | 6,642,864 / 73,071,504 | 6,642,864 / 73,071,504 | 4,440,261 / 10,377,313 | 168.8 / 4,732.2 | 144,082 / 260,179 |
| PushT, distractors | 29 | 6,642,864 / 73,071,504 | 6,642,864 / 73,071,504 | 4,447,262 / 10,413,917 | 214.1 / 4,432.9 | 144,082 / 260,179 |
| PushT, distractors | 43 | 6,642,864 / 73,071,504 | 6,642,864 / 73,071,504 | 4,448,162 / 10,337,907 | 212.7 / 4,519.4 | 144,082 / 260,179 |
| Cued turn, preliminary validation | 17 | 1,130,496 / 12,435,456 | 49,152 / 540,672 | 35,128 / 89,078 | 28.2 / 389.3 | 144,082 / 260,179 |
| Cued turn, preliminary validation | 29 | 1,130,496 / 12,435,456 | 49,152 / 540,672 | 35,026 / 85,155 | 28.1 / 476.5 | 144,082 / 260,179 |
| Cued turn, preliminary validation | 43 | 1,130,496 / 12,435,456 | 49,152 / 540,672 | 34,889 / 87,082 | 167.9 / 610.4 | 144,082 / 260,179 |
| Modified FetchSlide | 17 | 1,548,288 / 17,031,168 | 110,592 / 1,216,512 | 76,293 / 193,817 | 25.8 / 153.5 | 16,850 / 69,331 |
| Modified FetchSlide | 29 | 1,548,288 / 17,031,168 | 110,592 / 1,216,512 | 75,789 / 193,046 | 25.8 / 150.5 | 16,850 / 69,331 |
| Modified FetchSlide | 43 | 1,548,288 / 17,031,168 | 110,592 / 1,216,512 | 75,807 / 203,842 | 58.1 / 278.9 | 16,850 / 69,331 |
