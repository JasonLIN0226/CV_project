# PushT · Repeatability of the original comparisons

This diagnostic compares the earlier L40S fits with new H200 fits on exactly the same previously reported seed pairs. Both use CPU scores. Each comparison holds the archived supervised weights, continued CE checkpoint, frozen world model, seeds, episodes, software versions, DP schedule and evaluation fixed. The GPU and training execution changed together. Any difference measures run sensitivity. Its cause remains open.

Positive CE − DP favors DP on greedy final MSE. Change is the repeat gain minus the earlier gain. Intervals use the same 20,000 paired draws of 32 development families as B2b and condition on these fits. They do not describe training variability across reruns.

| Rendering | Start and feedback | Pairs | Earlier CE − DP [95%] | Repeat CE − DP [95%] | Change [95%] |
|---|---|---:|---:|---:|---:|
| Clean | Final | 6 | +0.00009 [-0.00198, +0.00217] | +0.00038 [-0.00185, +0.00267] | +0.00029 [-0.00007, +0.00092] |
| Clean | Mixed | 6 | +0.01430 [+0.00213, +0.02643] | -0.00576 [-0.01457, +0.00255] | -0.02006 [-0.03175, -0.00950] |
| Distractors | Final | 5 | -0.00342 [-0.01087, +0.00306] | -0.00356 [-0.01099, +0.00293] | -0.00014 [-0.00038, +0.00000] |
| Distractors | Mixed | 6 | +0.02777 [+0.01576, +0.04094] | +0.03272 [+0.01906, +0.04712] | +0.00494 [-0.00305, +0.01361] |

These are the original two-world-model comparisons. The earlier final-only distractor analysis omitted world model 29 with selector 17. The original mixed study used all six pairs. The primary B2b grid omits this seed pair throughout the distractor analysis.

Maximum initial greedy difference between runs was 0. Maximum per-episode final MSE drift on CPU rescoring was 0.

| Rendering | Start and feedback | World model | Selector | Earlier | Repeat |
|---|---|---:|---:|---:|---:|
| Clean | Final | 17 | 17 | -0.00349 | -0.00345 |
| Clean | Final | 17 | 29 | -0.00301 | -0.00329 |
| Clean | Final | 17 | 43 | +0.00029 | +0.00012 |
| Clean | Final | 29 | 17 | +0.00217 | +0.00217 |
| Clean | Final | 29 | 29 | -0.00223 | -0.00023 |
| Clean | Final | 29 | 43 | +0.00683 | +0.00698 |
| Clean | Mixed | 17 | 17 | +0.01194 | -0.01463 |
| Clean | Mixed | 17 | 29 | +0.03041 | +0.00594 |
| Clean | Mixed | 17 | 43 | +0.02017 | +0.00963 |
| Clean | Mixed | 29 | 17 | -0.00466 | -0.01967 |
| Clean | Mixed | 29 | 29 | -0.01325 | -0.01374 |
| Clean | Mixed | 29 | 43 | +0.04120 | -0.00208 |
| Distractors | Final | 17 | 17 | -0.00217 | -0.00217 |
| Distractors | Final | 17 | 29 | -0.00309 | -0.00309 |
| Distractors | Final | 17 | 43 | +0.00786 | +0.00786 |
| Distractors | Final | 29 | 29 | -0.01376 | -0.01446 |
| Distractors | Final | 29 | 43 | -0.00592 | -0.00592 |
| Distractors | Mixed | 17 | 17 | +0.04260 | +0.04090 |
| Distractors | Mixed | 17 | 29 | +0.02560 | +0.02743 |
| Distractors | Mixed | 17 | 43 | +0.03268 | +0.05139 |
| Distractors | Mixed | 29 | 17 | +0.02015 | +0.03388 |
| Distractors | Mixed | 29 | 29 | +0.03988 | +0.02972 |
| Distractors | Mixed | 29 | 43 | +0.00573 | +0.01297 |

[Paired receipts and intervals](repeatability.json)
