# Does the advantage change with the starting policy?

[Post hoc design](interaction_plan.md) · [Matched traces and intervals](interactions.json) · [Same-time physical replay](../acquisition_sparse_20261214/changes_replay.md)

Each gap is observed − imitation. The start difference is that gap with supervised initialization minus the gap from random weights. A positive MSE gap favors imitation. A positive retention gap favors observed training. Static and changing holds use identical commands and timing. The native comparison has no inserted wait. All figures measure the last query.

## Final MSE

| Start · paths | Native [95%] | Static +192 [95%] | Changing +192 [95%] |
|---|---:|---:|---:|
| Supervised · 16 | +0.02084 [+0.00501, +0.03717] | +0.01781 [+0.00286, +0.03308] | +0.01703 [+0.00204, +0.03164] |
| Random · 16 | +0.00134 [-0.01055, +0.01365] | -0.00040 [-0.01265, +0.01199] | -0.02078 [-0.04254, -0.00057] |
| Start difference · 16 | +0.01950 [-0.00218, +0.04148] | +0.01820 [-0.00238, +0.03949] | +0.03781 [+0.01116, +0.06559] |
| Supervised · 4 | -0.00506 [-0.01979, +0.01021] | -0.00771 [-0.02208, +0.00700] | -0.00539 [-0.02163, +0.01103] |
| Random · 4 | +0.01161 [-0.00376, +0.02729] | +0.00854 [-0.00729, +0.02456] | -0.00422 [-0.02330, +0.01598] |
| Start difference · 4 | -0.01667 [-0.03796, +0.00436] | -0.01625 [-0.03691, +0.00408] | -0.00117 [-0.02790, +0.02581] |

| Change in gap | Static − native [95%] | Changing − static [95%] | Changing − native [95%] |
|---|---:|---:|---:|
| Supervised · 16 | -0.00303 [-0.00711, +0.00150] | -0.00077 [-0.00674, +0.00486] | -0.00381 [-0.01078, +0.00298] |
| Random · 16 | -0.00173 [-0.01147, +0.00777] | -0.02038 [-0.03961, -0.00423] | -0.02211 [-0.04058, -0.00637] |
| Start difference · 16 | -0.00130 [-0.01113, +0.00935] | +0.01960 [+0.00059, +0.04211] | +0.01831 [-0.00012, +0.03949] |
| Supervised · 4 | -0.00264 [-0.00674, +0.00136] | +0.00232 [-0.00338, +0.00759] | -0.00033 [-0.00654, +0.00552] |
| Random · 4 | -0.00307 [-0.00820, +0.00112] | -0.01276 [-0.03122, +0.00654] | -0.01583 [-0.03271, +0.00146] |
| Start difference · 4 | +0.00042 [-0.00452, +0.00557] | +0.01508 [-0.00376, +0.03261] | +0.01550 [-0.00220, +0.03273] |
## Marker retention in percentage points

| Start · paths | Native [95%] | Static +192 [95%] | Changing +192 [95%] |
|---|---:|---:|---:|
| Supervised · 16 | -0.3 [-1.7, 1.0] | -0.3 [-1.7, 1.0] | 0.7 [-1.7, 3.1] |
| Random · 16 | -1.7 [-5.9, 2.1] | -0.7 [-6.2, 5.2] | 13.5 [6.2, 21.2] |
| Start difference · 16 | 1.4 [-2.8, 5.9] | 0.3 [-5.9, 5.9] | -12.8 [-20.8, -5.2] |
| Supervised · 4 | 0.0 [-1.7, 2.1] | 0.3 [-1.4, 2.4] | 0.3 [-2.1, 2.8] |
| Random · 4 | 0.0 [-4.2, 4.5] | 0.3 [-4.5, 5.6] | 2.4 [-4.5, 9.4] |
| Start difference · 4 | -0.0 [-4.9, 4.9] | -0.0 [-5.6, 5.2] | -2.1 [-9.7, 5.9] |

| Change in gap | Static − native [95%] | Changing − static [95%] | Changing − native [95%] |
|---|---:|---:|---:|
| Supervised · 16 | 0.0 [0.0, 0.0] | 1.0 [-0.7, 3.1] | 1.0 [-0.7, 3.1] |
| Random · 16 | 1.0 [-2.8, 5.6] | 14.2 [8.0, 21.2] | 15.3 [9.4, 21.9] |
| Start difference · 16 | -1.0 [-5.6, 2.8] | -13.2 [-19.8, -6.9] | -14.2 [-20.5, -8.7] |
| Supervised · 4 | 0.3 [0.0, 1.0] | 0.0 [-1.7, 2.1] | 0.3 [-1.4, 2.1] |
| Random · 4 | 0.3 [-0.7, 1.4] | 2.1 [-2.8, 6.9] | 2.4 [-2.4, 7.6] |
| Start difference · 4 | 0.0 [-1.4, 1.4] | -2.1 [-7.6, 3.5] | -2.1 [-8.0, 3.5] |

## Dependence on the three fitted seeds

Each estimate below leaves out one fitted world model and its paired selector seed for all four conditions. The endpoint is changing +192 final MSE. This check does not generate new training replicates.

| Start · paths | Omit 17,113 | Omit 29,127 | Omit 43,149 |
|---|---:|---:|---:|
| Supervised · 16 | +0.02071 | +0.01805 | +0.01234 |
| Random · 16 | -0.00539 | -0.03093 | -0.02601 |
| Supervised · 4 | -0.00328 | -0.00359 | -0.00930 |
| Random · 4 | -0.00228 | -0.00158 | -0.00880 |
| Start difference · 16 | +0.02610 | +0.04897 | +0.03834 |
| Start difference · 4 | -0.00100 | -0.00201 | -0.00050 |

Resampling uses 32 physical families and 20,000 paired draws. Both targets, initializations, hold conditions, all siblings and fitted seeds travel together. Intervals are exploratory and condition on the fitted seeds. The CPU and H200 groups also differ in path count. Cross-group comparisons cannot isolate path count.

The two independent encodings of the same RGB at step 236 of family 027 differed by at most 4.41e-06 after projection. We verified identical pixels and used the changing-condition vector for both streams at that step. Relative to replaying the original static encoding this changed 0 retained pairs. Maximum absolute change in final MSE was 8.94e-08. The two streams now match exactly on all features outside the hold.
