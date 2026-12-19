# PushT · Continued supervision only

This control measures the effect of switching the feedback schedule on the same supervised training pools, before comparing with RL. A positive mixed minus final-only difference means higher error or greater cue retention with mixed feedback. The final error averages +6 and +12, and mixed error gives equal weight to final and mean early error.

The distractor grid excludes world model 29 with selector 17 from every cell because the original final-only checkpoint could not be reconstructed exactly.

## Clean · 9 seed pairs

| Start | Metric | B0 | CE final only | CE mixed | Mixed − final only [95%] |
|---|---|---:|---:|---:|---:|
| Final | final | 0.41661 | 0.41786 | 0.56606 | +0.14820 [+0.12085, +0.17644] |
| Final | early | 0.92053 | 0.92094 | 0.76850 | -0.15245 [-0.18044, -0.12562] |
| Final | mixed | 0.66857 | 0.66940 | 0.66728 | -0.00212 [-0.02160, +0.01619] |
| Final | retention | 1.00000 | 1.00000 | 0.33449 | -0.66551 [-0.70833, -0.62153] |
| Mixed | final | 0.51470 | 0.41519 | 0.51989 | +0.10470 [+0.08180, +0.12711] |
| Mixed | early | 0.77432 | 0.92129 | 0.77051 | -0.15078 [-0.19104, -0.11208] |
| Mixed | mixed | 0.64451 | 0.66824 | 0.64520 | -0.02304 [-0.04245, -0.00411] |
| Mixed | retention | 0.55671 | 1.00000 | 0.55903 | -0.44097 [-0.51273, -0.37037] |

## Distractors · 8 seed pairs

| Start | Metric | B0 | CE final only | CE mixed | Mixed − final only [95%] |
|---|---|---:|---:|---:|---:|
| Final | final | 0.38292 | 0.38134 | 0.45945 | +0.07810 [+0.05884, +0.09901] |
| Final | early | 1.13190 | 1.12880 | 1.03212 | -0.09668 [-0.11389, -0.07986] |
| Final | mixed | 0.75741 | 0.75507 | 0.74578 | -0.00929 [-0.01953, +0.00069] |
| Final | retention | 0.99609 | 0.99740 | 0.67318 | -0.32422 [-0.38021, -0.27083] |
| Mixed | final | 0.42041 | 0.38797 | 0.42967 | +0.04170 [+0.02868, +0.05502] |
| Mixed | early | 1.05044 | 1.10974 | 1.04396 | -0.06578 [-0.07853, -0.05342] |
| Mixed | mixed | 0.73542 | 0.74885 | 0.73681 | -0.01204 [-0.01826, -0.00583] |
| Mixed | retention | 0.85677 | 0.99219 | 0.81901 | -0.17318 [-0.22266, -0.12630] |

## Reading the comparisons

Within a start, both CE objectives use the same sampled memory states, with targets recomputed for each schedule. DP weights states by its own policy. A start effect can include changes in the supervised state distribution. A feedback effect alone cannot establish a temporal trade-off. Check early and final errors for opposing changes.

Selector linear multiply–accumulates after B0 match to the nearest supervised pool. Each interval uses 20,000 paired resamples of 32 development families. Each family averages its three siblings and every included seed pair. Intervals condition on the fitted seeds and are unadjusted for multiple comparisons. [Per-family and per-seed details](cross_both_omit_ce.json)
