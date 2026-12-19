# PushT · Does the starting selector or later feedback change the RL gain?

Each row starts two copies of the same supervised selector (B0). One continues cross-entropy training (CE). The other optimizes expected prediction error by exact dynamic programming (DP). Both use the same frozen world model. Feedback is final-only or a 50/50 mix of final and early errors.

**Primary outcome** is greedy final prediction MSE averaged over +6 and +12. Lower is better. **Positive CE − DP favors DP.** A positive B0 − DP also means DP improved on its own start. The cue fraction has the opposite direction, with higher retention indicating more cues kept.

## Clean · 3 seed pairs

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Final | Final | 0.42064 | 0.42097 | 0.42318 | -0.00221 [-0.00490, +0.00046] | -0.00254 [-0.00489, -0.00033] | -0.00033 [-0.00243, +0.00178] |
| Final | Mixed | 0.42064 | 0.56899 | 0.41993 | +0.14906 [+0.11857, +0.18061] | +0.00071 [-0.00523, +0.00626] | -0.14835 [-0.17964, -0.11842] |
| Mixed | Final | 0.51367 | 0.41993 | 0.42157 | -0.00163 [-0.00720, +0.00299] | +0.09210 [+0.07150, +0.11283] | +0.09373 [+0.07275, +0.11514] |
| Mixed | Mixed | 0.51367 | 0.52755 | 0.52724 | +0.00031 [-0.01596, +0.01619] | -0.01357 [-0.03238, +0.00385] | -0.01388 [-0.02643, -0.00117] |

### What changes the DP advantage?

Each switch goes from final-only to mixed. Positive values mean the switch increases the MSE advantage of DP over CE. The interaction measures how much the feedback effect differs by start.

| Change in CE − DP | Final MSE [95%] | Early MSE [95%] | Mixed MSE [95%] |
|---|---:|---:|---:|
| Switch feedback after a final start | +0.15127 [+0.12102, +0.18273] | -0.13524 [-0.16956, -0.10293] | +0.00801 [-0.01336, +0.02860] |
| Switch feedback after a mixed start | +0.00195 [-0.01563, +0.01921] | -0.00190 [-0.02004, +0.01603] | +0.00002 [-0.00561, +0.00598] |
| Switch start with final feedback | +0.00057 [-0.00483, +0.00484] | +0.00339 [-0.00169, +0.00881] | +0.00198 [-0.00044, +0.00442] |
| Switch start with mixed feedback | -0.14875 [-0.18168, -0.11679] | +0.13672 [+0.10585, +0.16917] | -0.00601 [-0.02589, +0.01464] |
| Switch feedback, averaged over starts | +0.07661 [+0.05795, +0.09652] | -0.06857 [-0.09029, -0.04784] | +0.00402 [-0.00748, +0.01530] |
| Switch start, averaged over feedback | -0.07409 [-0.09119, -0.05774] | +0.07006 [+0.05455, +0.08643] | -0.00202 [-0.01188, +0.00834] |
| Feedback effect at mixed start − at final start | -0.14932 [-0.18215, -0.11726] | +0.13333 [+0.10211, +0.16659] | -0.00799 [-0.02818, +0.01287] |

### Which training rule drives the change?

These are changes in final MSE reduction relative to each starting selector. The DP column minus the CE column gives the effect above. A negative CE change can increase the relative advantage of DP even if its own gain stays flat.

| Change | DP gain over B0 [95%] | CE gain over B0 [95%] |
|---|---:|---:|
| Switch feedback after a final start | +0.00324 [-0.00288, +0.00935] | -0.14802 [-0.17918, -0.11846] |
| Switch feedback after a mixed start | -0.10567 [-0.13112, -0.08146] | -0.10762 [-0.12737, -0.08679] |
| Switch start with final feedback | +0.09463 [+0.07430, +0.11511] | +0.09406 [+0.07270, +0.11601] |
| Switch start with mixed feedback | -0.01428 [-0.03294, +0.00290] | +0.13447 [+0.10406, +0.16622] |
| Switch feedback, averaged over starts | -0.05121 [-0.06484, -0.03833] | -0.12782 [-0.14984, -0.10547] |
| Switch start, averaged over feedback | +0.04018 [+0.02556, +0.05487] | +0.11427 [+0.09116, +0.13823] |
| Feedback effect at mixed start − at final start | -0.10891 [-0.13401, -0.08524] | +0.04040 [+0.01440, +0.06702] |

### Forecast and retention diagnostics

| Start | Feedback | Policy | Final MSE | Early MSE | Mixed MSE | Cue kept | Expected final MSE at τ = 1 |
|---|---|---|---:|---:|---:|---:|---:|
| Final | Final | B0 | 0.42064 | 0.90201 | 0.66133 | 100.00% | 0.59115 |
| Final | Final | CE | 0.42097 | 0.90317 | 0.66207 | 100.00% | 0.59557 |
| Final | Final | DP | 0.42318 | 0.90376 | 0.66347 | 100.00% | 0.42273 |
| Final | Mixed | B0 | 0.42064 | 0.90201 | 0.66133 | 100.00% | 0.59115 |
| Final | Mixed | CE | 0.56899 | 0.76446 | 0.66673 | 32.29% | 0.61338 |
| Final | Mixed | DP | 0.41993 | 0.90029 | 0.66011 | 98.96% | 0.42015 |
| Mixed | Final | B0 | 0.51367 | 0.76906 | 0.64136 | 56.94% | 0.61165 |
| Mixed | Final | CE | 0.41993 | 0.90564 | 0.66279 | 100.00% | 0.59447 |
| Mixed | Final | DP | 0.42157 | 0.90285 | 0.66221 | 100.00% | 0.42168 |
| Mixed | Mixed | B0 | 0.51367 | 0.76906 | 0.64136 | 56.94% | 0.61165 |
| Mixed | Mixed | CE | 0.52755 | 0.76182 | 0.64468 | 53.47% | 0.61277 |
| Mixed | Mixed | DP | 0.52724 | 0.76093 | 0.64408 | 56.25% | 0.52462 |

| Start | Feedback | CE − DP early MSE [95%] | CE − DP mixed MSE [95%] | CE − DP cue fraction [95%] |
|---|---|---:|---:|---:|
| Final | Final | -0.00059 [-0.00360, +0.00234] | -0.00140 [-0.00338, +0.00059] | +0.00000 [+0.00000, +0.00000] |
| Final | Mixed | -0.13583 [-0.17065, -0.10279] | +0.00661 [-0.01495, +0.02749] | -0.66667 [-0.73264, -0.59722] |
| Mixed | Final | +0.00280 [-0.00162, +0.00744] | +0.00058 [-0.00180, +0.00278] | +0.00000 [+0.00000, +0.00000] |
| Mixed | Mixed | +0.00089 [-0.01710, +0.01869] | +0.00060 [-0.00561, +0.00742] | -0.02778 [-0.07986, +0.02431] |

### Additional training per fit

| Policy | Device | Mean updates | Mean selector linear MACs | Mean training seconds |
|---|---|---:|---:|---:|
| CE | CPU | 42,055.0 | 110,094,292,129,536 | 412.49 |
| DP | NVIDIA H200 | 1,350.0 | 110,094,291,763,200 | 78.70 |

The largest final MSE change on CPU rescoring was 0.

## Reading the comparisons

Within a start, both CE objectives use the same sampled memory states, with targets recomputed for each schedule. DP weights states by its own policy. A start effect can include changes in the supervised state distribution. A feedback effect alone cannot establish a temporal trade-off. Check early and final errors for opposing changes.

Selector linear multiply–accumulates after B0 match to the nearest supervised pool. Each interval uses 20,000 paired resamples of 32 development families. Each family averages its three siblings and every included seed pair. Intervals condition on the fitted seeds and are unadjusted for multiple comparisons. [Per-family and per-seed details](first_v5b.json)
