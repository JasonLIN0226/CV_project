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

## Distractors · 3 seed pairs

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Final | Final | 0.38629 | 0.38416 | 0.38329 | +0.00087 [-0.00487, +0.00650] | +0.00300 [-0.00193, +0.00775] | +0.00213 [-0.00199, +0.00616] |
| Final | Mixed | 0.38629 | 0.45945 | 0.38990 | +0.06956 [+0.04666, +0.09330] | -0.00361 [-0.01639, +0.00856] | -0.07316 [-0.09700, -0.05072] |
| Mixed | Final | 0.43082 | 0.38258 | 0.38087 | +0.00171 [-0.01178, +0.01403] | +0.04995 [+0.03002, +0.07045] | +0.04824 [+0.03182, +0.06559] |
| Mixed | Mixed | 0.43082 | 0.43975 | 0.39985 | +0.03991 [+0.02189, +0.05904] | +0.03097 [+0.01639, +0.04597] | -0.00894 [-0.02488, +0.00518] |

### What changes the DP advantage?

Each switch goes from final-only to mixed. Positive values mean the switch increases the MSE advantage of DP over CE. The interaction measures how much the feedback effect differs by start.

| Change in CE − DP | Final MSE [95%] | Early MSE [95%] | Mixed MSE [95%] |
|---|---:|---:|---:|
| Switch feedback after a final start | +0.06869 [+0.04754, +0.09054] | -0.02434 [-0.04019, -0.00989] | +0.02218 [+0.01353, +0.03118] |
| Switch feedback after a mixed start | +0.03820 [+0.01751, +0.06078] | -0.00379 [-0.02186, +0.01313] | +0.01720 [+0.00649, +0.02712] |
| Switch start with final feedback | +0.00085 [-0.01053, +0.01058] | -0.00235 [-0.01387, +0.00924] | -0.00075 [-0.00809, +0.00652] |
| Switch start with mixed feedback | -0.02965 [-0.05430, -0.00536] | +0.01820 [-0.00279, +0.04132] | -0.00572 [-0.01642, +0.00520] |
| Switch feedback, averaged over starts | +0.05344 [+0.03839, +0.06999] | -0.01406 [-0.02418, -0.00468] | +0.01969 [+0.01244, +0.02711] |
| Switch start, averaged over feedback | -0.01440 [-0.02600, -0.00241] | +0.00792 [-0.00332, +0.02003] | -0.00324 [-0.01004, +0.00372] |
| Feedback effect at mixed start − at final start | -0.03049 [-0.05947, +0.00003] | +0.02055 [-0.00548, +0.04777] | -0.00497 [-0.01706, +0.00748] |

### Which training rule drives the change?

These are changes in final MSE reduction relative to each starting selector. The DP column minus the CE column gives the effect above. A negative CE change can increase the relative advantage of DP even if its own gain stays flat.

| Change | DP gain over B0 [95%] | CE gain over B0 [95%] |
|---|---:|---:|
| Switch feedback after a final start | -0.00661 [-0.01882, +0.00545] | -0.07530 [-0.09817, -0.05380] |
| Switch feedback after a mixed start | -0.01898 [-0.03698, -0.00084] | -0.05718 [-0.07421, -0.04070] |
| Switch start with final feedback | +0.04695 [+0.02764, +0.06668] | +0.04610 [+0.02818, +0.06457] |
| Switch start with mixed feedback | +0.03458 [+0.01487, +0.05558] | +0.06423 [+0.03694, +0.09295] |
| Switch feedback, averaged over starts | -0.01279 [-0.02607, +0.00028] | -0.06624 [-0.08329, -0.04999] |
| Switch start, averaged over feedback | +0.04076 [+0.02297, +0.05955] | +0.05516 [+0.03438, +0.07657] |
| Feedback effect at mixed start − at final start | -0.01237 [-0.02776, +0.00443] | +0.01812 [-0.00189, +0.03953] |

### Forecast and retention diagnostics

| Start | Feedback | Policy | Final MSE | Early MSE | Mixed MSE | Cue kept | Expected final MSE at τ = 1 |
|---|---|---|---:|---:|---:|---:|---:|
| Final | Final | B0 | 0.38629 | 1.11681 | 0.75155 | 99.65% | 0.54792 |
| Final | Final | CE | 0.38416 | 1.11077 | 0.74746 | 99.65% | 0.55033 |
| Final | Final | DP | 0.38329 | 1.12830 | 0.75579 | 100.00% | 0.38355 |
| Final | Mixed | B0 | 0.38629 | 1.11681 | 0.75155 | 99.65% | 0.54792 |
| Final | Mixed | CE | 0.45945 | 1.03684 | 0.74815 | 67.71% | 0.55983 |
| Final | Mixed | DP | 0.38990 | 1.07870 | 0.73430 | 99.31% | 0.38927 |
| Mixed | Final | B0 | 0.43082 | 1.04077 | 0.73580 | 81.94% | 0.55627 |
| Mixed | Final | CE | 0.38258 | 1.10599 | 0.74428 | 99.31% | 0.54984 |
| Mixed | Final | DP | 0.38087 | 1.12586 | 0.75336 | 100.00% | 0.38120 |
| Mixed | Mixed | B0 | 0.43082 | 1.04077 | 0.73580 | 81.94% | 0.55627 |
| Mixed | Mixed | CE | 0.43975 | 1.03980 | 0.73978 | 78.47% | 0.55713 |
| Mixed | Mixed | DP | 0.39985 | 1.06346 | 0.73166 | 92.71% | 0.40102 |

| Start | Feedback | CE − DP early MSE [95%] | CE − DP mixed MSE [95%] | CE − DP cue fraction [95%] |
|---|---|---:|---:|---:|
| Final | Final | -0.01752 [-0.02387, -0.01157] | -0.00833 [-0.01292, -0.00407] | -0.00347 [-0.01042, +0.00000] |
| Final | Mixed | -0.04186 [-0.05670, -0.02787] | +0.01385 [+0.00456, +0.02346] | -0.31597 [-0.39583, -0.23958] |
| Mixed | Final | -0.01987 [-0.03096, -0.00909] | -0.00908 [-0.01717, -0.00126] | -0.00694 [-0.01736, +0.00000] |
| Mixed | Mixed | -0.02367 [-0.03806, -0.00971] | +0.00812 [-0.00003, +0.01636] | -0.14236 [-0.20139, -0.09028] |

### Additional training per fit

| Policy | Device | Mean updates | Mean selector linear MACs | Mean training seconds |
|---|---|---:|---:|---:|
| CE | CPU | 42,055.0 | 110,094,292,129,536 | 626.66 |
| DP | NVIDIA H200 | 1,350.0 | 110,094,291,763,200 | 78.68 |

The largest final MSE change on CPU rescoring was 0.

## Reading the comparisons

Within a start, both CE objectives use the same sampled memory states, with targets recomputed for each schedule. DP weights states by its own policy. A start effect can include changes in the supervised state distribution. A feedback effect alone cannot establish a temporal trade-off. Check early and final errors for opposing changes.

Selector linear multiply–accumulates after B0 match to the nearest supervised pool. Each interval uses 20,000 paired resamples of 32 development families. Each family averages its three siblings and every included seed pair. Intervals condition on the fitted seeds and are unadjusted for multiple comparisons. [Per-family and per-seed details](first_both.json)
