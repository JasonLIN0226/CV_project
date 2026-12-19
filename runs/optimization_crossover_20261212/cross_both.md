# PushT · Does the starting selector or later feedback change the RL gain?

Each row starts two copies of the same supervised selector (B0). One continues cross-entropy training (CE). The other optimizes expected prediction error by exact dynamic programming (DP). Both use the same frozen world model. Feedback is final-only or a 50/50 mix of final and early errors.

**Primary outcome** is greedy final prediction MSE averaged over +6 and +12. Lower is better. **Positive CE − DP favors DP.** A positive B0 − DP also means DP improved on its own start. The cue fraction has the opposite direction, with higher retention indicating more cues kept.

**Distractor sensitivity analysis.** World model 29 and selector 17 use a rebuilt final-only starting checkpoint shared by both objectives and both training rules. The mixed starting checkpoint is original.

## Clean · 9 seed pairs

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Final | Final | 0.41661 | 0.41786 | 0.41823 | -0.00036 [-0.00364, +0.00256] | -0.00162 [-0.00482, +0.00118] | -0.00126 [-0.00251, -0.00018] |
| Final | Mixed | 0.41661 | 0.56606 | 0.41565 | +0.15041 [+0.12378, +0.17785] | +0.00096 [-0.00447, +0.00751] | -0.14946 [-0.17753, -0.12217] |
| Mixed | Final | 0.51470 | 0.41519 | 0.41803 | -0.00284 [-0.00574, -0.00035] | +0.09667 [+0.07390, +0.11934] | +0.09950 [+0.07708, +0.12165] |
| Mixed | Mixed | 0.51470 | 0.51989 | 0.51797 | +0.00192 [-0.00546, +0.00986] | -0.00327 [-0.01328, +0.00602] | -0.00519 [-0.01245, +0.00169] |

### What changes the DP advantage?

Each switch goes from final-only to mixed. Positive values mean the switch increases the MSE advantage of DP over CE. The interaction measures how much the feedback effect differs by start.

| Change in CE − DP | Final MSE [95%] | Early MSE [95%] | Mixed MSE [95%] |
|---|---:|---:|---:|
| Switch feedback after a final start | +0.15078 [+0.12403, +0.17851] | -0.14183 [-0.16868, -0.11612] | +0.00447 [-0.01384, +0.02188] |
| Switch feedback after a mixed start | +0.00476 [-0.00309, +0.01373] | +0.00351 [-0.00790, +0.01479] | +0.00413 [-0.00099, +0.00977] |
| Switch start with final feedback | -0.00248 [-0.00551, +0.00011] | +0.00223 [-0.00095, +0.00564] | -0.00013 [-0.00208, +0.00192] |
| Switch start with mixed feedback | -0.14849 [-0.17715, -0.12061] | +0.14756 [+0.12314, +0.17193] | -0.00047 [-0.01784, +0.01770] |
| Switch feedback, averaged over starts | +0.07777 [+0.06396, +0.09264] | -0.06916 [-0.08577, -0.05343] | +0.00430 [-0.00572, +0.01391] |
| Switch start, averaged over feedback | -0.07548 [-0.08985, -0.06147] | +0.07489 [+0.06256, +0.08732] | -0.00030 [-0.00914, +0.00892] |
| Feedback effect at mixed start − at final start | -0.14602 [-0.17465, -0.11810] | +0.14533 [+0.12098, +0.16962] | -0.00034 [-0.01764, +0.01779] |

### Which training rule drives the change?

These are changes in final MSE reduction relative to each starting selector. The DP column minus the CE column gives the effect above. A negative CE change can increase the relative advantage of DP even if its own gain stays flat.

| Change | DP gain over B0 [95%] | CE gain over B0 [95%] |
|---|---:|---:|
| Switch feedback after a final start | +0.00258 [-0.00424, +0.01160] | -0.14820 [-0.17644, -0.12085] |
| Switch feedback after a mixed start | -0.09994 [-0.12332, -0.07649] | -0.10470 [-0.12711, -0.08180] |
| Switch start with final feedback | +0.09829 [+0.07565, +0.12055] | +0.10076 [+0.07830, +0.12314] |
| Switch start with mixed feedback | -0.00423 [-0.01510, +0.00613] | +0.14426 [+0.11756, +0.17123] |
| Switch feedback, averaged over starts | -0.04868 [-0.06218, -0.03492] | -0.12645 [-0.14966, -0.10340] |
| Switch start, averaged over feedback | +0.04703 [+0.03301, +0.06057] | +0.12251 [+0.10008, +0.14528] |
| Feedback effect at mixed start − at final start | -0.10251 [-0.12421, -0.08080] | +0.04350 [+0.02370, +0.06365] |

### Forecast and retention diagnostics

| Start | Feedback | Policy | Final MSE | Early MSE | Mixed MSE | Cue kept | Expected final MSE at τ = 1 |
|---|---|---|---:|---:|---:|---:|---:|
| Final | Final | B0 | 0.41661 | 0.92053 | 0.66857 | 100.00% | 0.59012 |
| Final | Final | CE | 0.41786 | 0.92094 | 0.66940 | 100.00% | 0.59210 |
| Final | Final | DP | 0.41823 | 0.92226 | 0.67024 | 100.00% | 0.41806 |
| Final | Mixed | B0 | 0.41661 | 0.92053 | 0.66857 | 100.00% | 0.59012 |
| Final | Mixed | CE | 0.56606 | 0.76850 | 0.66728 | 33.45% | 0.61322 |
| Final | Mixed | DP | 0.41565 | 0.91164 | 0.66365 | 98.38% | 0.41596 |
| Mixed | Final | B0 | 0.51470 | 0.77432 | 0.64451 | 55.67% | 0.60970 |
| Mixed | Final | CE | 0.41519 | 0.92129 | 0.66824 | 100.00% | 0.59094 |
| Mixed | Final | DP | 0.41803 | 0.92039 | 0.66921 | 100.00% | 0.41801 |
| Mixed | Mixed | B0 | 0.51470 | 0.77432 | 0.64451 | 55.67% | 0.60970 |
| Mixed | Mixed | CE | 0.51989 | 0.77051 | 0.64520 | 55.90% | 0.60834 |
| Mixed | Mixed | DP | 0.51797 | 0.76610 | 0.64204 | 56.71% | 0.51766 |

| Start | Feedback | CE − DP early MSE [95%] | CE − DP mixed MSE [95%] | CE − DP cue fraction [95%] |
|---|---|---:|---:|---:|
| Final | Final | -0.00132 [-0.00374, +0.00098] | -0.00084 [-0.00307, +0.00089] | +0.00000 [+0.00000, +0.00000] |
| Final | Mixed | -0.14315 [-0.17032, -0.11686] | +0.00363 [-0.01479, +0.02117] | -0.64931 [-0.69097, -0.60648] |
| Mixed | Final | +0.00091 [-0.00131, +0.00324] | -0.00097 [-0.00245, +0.00045] | +0.00000 [+0.00000, +0.00000] |
| Mixed | Mixed | +0.00441 [-0.00692, +0.01540] | +0.00317 [-0.00203, +0.00888] | -0.00810 [-0.03588, +0.01736] |

### Additional training per fit

| Policy | Device | Mean updates | Mean selector linear MACs | Mean training seconds |
|---|---|---:|---:|---:|
| CE | CPU | 42,055.0 | 110,094,292,129,536 | 397.02 |
| DP | NVIDIA H200 | 1,350.0 | 110,094,291,763,200 | 78.67 |

The largest final MSE change on CPU rescoring was 0.

## Distractors · 9 seed pairs

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Final | Final | 0.38347 | 0.38167 | 0.38698 | -0.00531 [-0.01148, -0.00026] | -0.00352 [-0.01013, +0.00160] | +0.00179 [-0.00128, +0.00485] |
| Final | Mixed | 0.38347 | 0.46045 | 0.38749 | +0.07295 [+0.05542, +0.09250] | -0.00403 [-0.01269, +0.00535] | -0.07698 [-0.10045, -0.05565] |
| Mixed | Final | 0.42215 | 0.38752 | 0.38943 | -0.00191 [-0.00982, +0.00533] | +0.03271 [+0.01743, +0.04805] | +0.03462 [+0.02207, +0.04731] |
| Mixed | Mixed | 0.42215 | 0.43013 | 0.40293 | +0.02720 [+0.01610, +0.03942] | +0.01922 [+0.00890, +0.02981] | -0.00798 [-0.01746, +0.00067] |

### What changes the DP advantage?

Each switch goes from final-only to mixed. Positive values mean the switch increases the MSE advantage of DP over CE. The interaction measures how much the feedback effect differs by start.

| Change in CE − DP | Final MSE [95%] | Early MSE [95%] | Mixed MSE [95%] |
|---|---:|---:|---:|
| Switch feedback after a final start | +0.07826 [+0.06228, +0.09604] | -0.03858 [-0.05259, -0.02566] | +0.01984 [+0.01236, +0.02734] |
| Switch feedback after a mixed start | +0.02911 [+0.01676, +0.04192] | +0.00843 [-0.00360, +0.02023] | +0.01877 [+0.01193, +0.02536] |
| Switch start with final feedback | +0.00340 [-0.00195, +0.00856] | -0.01337 [-0.01934, -0.00787] | -0.00499 [-0.00898, -0.00107] |
| Switch start with mixed feedback | -0.04575 [-0.06394, -0.02867] | +0.03363 [+0.01652, +0.05206] | -0.00606 [-0.01328, +0.00136] |
| Switch feedback, averaged over starts | +0.05369 [+0.04261, +0.06548] | -0.01507 [-0.02389, -0.00657] | +0.01931 [+0.01329, +0.02488] |
| Switch start, averaged over feedback | -0.02118 [-0.03021, -0.01268] | +0.01013 [+0.00128, +0.01964] | -0.00552 [-0.00957, -0.00124] |
| Feedback effect at mixed start − at final start | -0.04915 [-0.06895, -0.03057] | +0.04701 [+0.02859, +0.06602] | -0.00107 [-0.00924, +0.00728] |

### Which training rule drives the change?

These are changes in final MSE reduction relative to each starting selector. The DP column minus the CE column gives the effect above. A negative CE change can increase the relative advantage of DP even if its own gain stays flat.

| Change | DP gain over B0 [95%] | CE gain over B0 [95%] |
|---|---:|---:|
| Switch feedback after a final start | -0.00051 [-0.00976, +0.00925] | -0.07877 [-0.10070, -0.05890] |
| Switch feedback after a mixed start | -0.01349 [-0.02837, +0.00178] | -0.04260 [-0.05621, -0.02968] |
| Switch start with final feedback | +0.03623 [+0.02136, +0.05120] | +0.03283 [+0.01867, +0.04707] |
| Switch start with mixed feedback | +0.02325 [+0.00893, +0.03770] | +0.06900 [+0.04698, +0.09341] |
| Switch feedback, averaged over starts | -0.00700 [-0.01767, +0.00403] | -0.06069 [-0.07665, -0.04557] |
| Switch start, averaged over feedback | +0.02974 [+0.01661, +0.04295] | +0.05092 [+0.03396, +0.06880] |
| Feedback effect at mixed start − at final start | -0.01298 [-0.02534, +0.00000] | +0.03617 [+0.02071, +0.05360] |

### Forecast and retention diagnostics

| Start | Feedback | Policy | Final MSE | Early MSE | Mixed MSE | Cue kept | Expected final MSE at τ = 1 |
|---|---|---|---:|---:|---:|---:|---:|
| Final | Final | B0 | 0.38347 | 1.13360 | 0.75854 | 99.65% | 0.54471 |
| Final | Final | CE | 0.38167 | 1.13082 | 0.75625 | 99.77% | 0.54564 |
| Final | Final | DP | 0.38698 | 1.14288 | 0.76493 | 100.00% | 0.38651 |
| Final | Mixed | B0 | 0.38347 | 1.13360 | 0.75854 | 99.65% | 0.54471 |
| Final | Mixed | CE | 0.46045 | 1.03443 | 0.74744 | 67.36% | 0.55805 |
| Final | Mixed | DP | 0.38749 | 1.08506 | 0.73628 | 98.84% | 0.38778 |
| Mixed | Final | B0 | 0.42215 | 1.05168 | 0.73692 | 85.30% | 0.55429 |
| Mixed | Final | CE | 0.38752 | 1.11248 | 0.75000 | 99.31% | 0.54906 |
| Mixed | Final | DP | 0.38943 | 1.13790 | 0.76367 | 100.00% | 0.38908 |
| Mixed | Mixed | B0 | 0.42215 | 1.05168 | 0.73692 | 85.30% | 0.55429 |
| Mixed | Mixed | CE | 0.43013 | 1.04681 | 0.73847 | 81.83% | 0.55383 |
| Mixed | Mixed | DP | 0.40293 | 1.06380 | 0.73336 | 90.86% | 0.40333 |

| Start | Feedback | CE − DP early MSE [95%] | CE − DP mixed MSE [95%] | CE − DP cue fraction [95%] |
|---|---|---:|---:|---:|
| Final | Final | -0.01205 [-0.01577, -0.00839] | -0.00868 [-0.01262, -0.00518] | -0.00231 [-0.00694, +0.00000] |
| Final | Mixed | -0.05063 [-0.06497, -0.03769] | +0.01116 [+0.00333, +0.01910] | -0.31481 [-0.36690, -0.26389] |
| Mixed | Final | -0.02543 [-0.03253, -0.01889] | -0.01367 [-0.01933, -0.00868] | -0.00694 [-0.01968, +0.00000] |
| Mixed | Mixed | -0.01700 [-0.02714, -0.00722] | +0.00510 [-0.00065, +0.01058] | -0.09028 [-0.11921, -0.06250] |

### Additional training per fit

| Policy | Device | Mean updates | Mean selector linear MACs | Mean training seconds |
|---|---|---:|---:|---:|
| CE | CPU | 42,055.0 | 110,094,292,129,536 | 498.92 |
| DP | NVIDIA H200 | 1,350.0 | 110,094,291,763,200 | 78.67 |

The largest final MSE change on CPU rescoring was 0.

## Reading the comparisons

Within a start, both CE objectives use the same sampled memory states, with targets recomputed for each schedule. DP weights states by its own policy. A start effect can include changes in the supervised state distribution. A feedback effect alone cannot establish a temporal trade-off. Check early and final errors for opposing changes.

Selector linear multiply–accumulates after B0 match to the nearest supervised pool. Each interval uses 20,000 paired resamples of 32 development families. Each family averages its three siblings and every included seed pair. Intervals condition on the fitted seeds and are unadjusted for multiple comparisons. [Per-family and per-seed details](cross_both.json)
