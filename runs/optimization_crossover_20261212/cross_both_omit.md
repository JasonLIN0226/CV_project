# PushT · Does the starting selector or later feedback change the RL gain?

Each row starts two copies of the same supervised selector (B0). One continues cross-entropy training (CE). The other optimizes expected prediction error by exact dynamic programming (DP). Both use the same frozen world model. Feedback is final-only or a 50/50 mix of final and early errors.

**Primary outcome** is greedy final prediction MSE averaged over +6 and +12. Lower is better. **Positive CE − DP favors DP.** A positive B0 − DP also means DP improved on its own start. The cue fraction has the opposite direction, with higher retention indicating more cues kept.

The distractor grid excludes world model 29 with selector 17 from every cell because the original final-only checkpoint could not be reconstructed exactly.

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

## Distractors · 8 seed pairs

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Final | Final | 0.38292 | 0.38134 | 0.38630 | -0.00496 [-0.01009, -0.00019] | -0.00338 [-0.00946, +0.00162] | +0.00158 [-0.00192, +0.00483] |
| Final | Mixed | 0.38292 | 0.45945 | 0.38816 | +0.07128 [+0.05345, +0.09062] | -0.00524 [-0.01473, +0.00419] | -0.07653 [-0.09899, -0.05585] |
| Mixed | Final | 0.42041 | 0.38797 | 0.38893 | -0.00096 [-0.00815, +0.00572] | +0.03148 [+0.01638, +0.04668] | +0.03244 [+0.01959, +0.04566] |
| Mixed | Mixed | 0.42041 | 0.42967 | 0.40330 | +0.02636 [+0.01586, +0.03766] | +0.01711 [+0.00692, +0.02770] | -0.00926 [-0.01867, -0.00054] |

### What changes the DP advantage?

Each switch goes from final-only to mixed. Positive values mean the switch increases the MSE advantage of DP over CE. The interaction measures how much the feedback effect differs by start.

| Change in CE − DP | Final MSE [95%] | Early MSE [95%] | Mixed MSE [95%] |
|---|---:|---:|---:|
| Switch feedback after a final start | +0.07624 [+0.06023, +0.09383] | -0.03945 [-0.05449, -0.02561] | +0.01840 [+0.01063, +0.02590] |
| Switch feedback after a mixed start | +0.02733 [+0.01534, +0.03962] | +0.00744 [-0.00439, +0.01867] | +0.01738 [+0.01036, +0.02393] |
| Switch start with final feedback | +0.00400 [-0.00132, +0.00930] | -0.01377 [-0.01969, -0.00806] | -0.00489 [-0.00918, -0.00050] |
| Switch start with mixed feedback | -0.04492 [-0.06434, -0.02675] | +0.03311 [+0.01569, +0.05162] | -0.00590 [-0.01336, +0.00172] |
| Switch feedback, averaged over starts | +0.05178 [+0.04144, +0.06256] | -0.01600 [-0.02534, -0.00722] | +0.01789 [+0.01199, +0.02325] |
| Switch start, averaged over feedback | -0.02046 [-0.02994, -0.01151] | +0.00967 [+0.00064, +0.01937] | -0.00540 [-0.00949, -0.00102] |
| Feedback effect at mixed start − at final start | -0.04891 [-0.07012, -0.02897] | +0.04689 [+0.02808, +0.06610] | -0.00101 [-0.00990, +0.00784] |

### Which training rule drives the change?

These are changes in final MSE reduction relative to each starting selector. The DP column minus the CE column gives the effect above. A negative CE change can increase the relative advantage of DP even if its own gain stays flat.

| Change | DP gain over B0 [95%] | CE gain over B0 [95%] |
|---|---:|---:|
| Switch feedback after a final start | -0.00186 [-0.01090, +0.00739] | -0.07810 [-0.09901, -0.05884] |
| Switch feedback after a mixed start | -0.01437 [-0.02972, +0.00147] | -0.04170 [-0.05502, -0.02868] |
| Switch start with final feedback | +0.03486 [+0.02027, +0.04984] | +0.03087 [+0.01590, +0.04628] |
| Switch start with mixed feedback | +0.02235 [+0.00786, +0.03688] | +0.06727 [+0.04539, +0.09115] |
| Switch feedback, averaged over starts | -0.00812 [-0.01887, +0.00313] | -0.05990 [-0.07467, -0.04544] |
| Switch start, averaged over feedback | +0.02861 [+0.01561, +0.04183] | +0.04907 [+0.03209, +0.06665] |
| Feedback effect at mixed start − at final start | -0.01251 [-0.02512, +0.00097] | +0.03640 [+0.01995, +0.05482] |

### Forecast and retention diagnostics

| Start | Feedback | Policy | Final MSE | Early MSE | Mixed MSE | Cue kept | Expected final MSE at τ = 1 |
|---|---|---|---:|---:|---:|---:|---:|
| Final | Final | B0 | 0.38292 | 1.13190 | 0.75741 | 99.61% | 0.54496 |
| Final | Final | CE | 0.38134 | 1.12880 | 0.75507 | 99.74% | 0.54637 |
| Final | Final | DP | 0.38630 | 1.14053 | 0.76341 | 100.00% | 0.38593 |
| Final | Mixed | B0 | 0.38292 | 1.13190 | 0.75741 | 99.61% | 0.54496 |
| Final | Mixed | CE | 0.45945 | 1.03212 | 0.74578 | 67.32% | 0.55786 |
| Final | Mixed | DP | 0.38816 | 1.08329 | 0.73573 | 98.70% | 0.38861 |
| Mixed | Final | B0 | 0.42041 | 1.05044 | 0.73542 | 85.68% | 0.55473 |
| Mixed | Final | CE | 0.38797 | 1.10974 | 0.74885 | 99.22% | 0.55000 |
| Mixed | Final | DP | 0.38893 | 1.13524 | 0.76208 | 100.00% | 0.38847 |
| Mixed | Mixed | B0 | 0.42041 | 1.05044 | 0.73542 | 85.68% | 0.55473 |
| Mixed | Mixed | CE | 0.42967 | 1.04396 | 0.73681 | 81.90% | 0.55494 |
| Mixed | Mixed | DP | 0.40330 | 1.06202 | 0.73266 | 90.49% | 0.40379 |

| Start | Feedback | CE − DP early MSE [95%] | CE − DP mixed MSE [95%] | CE − DP cue fraction [95%] |
|---|---|---:|---:|---:|
| Final | Final | -0.01173 [-0.01555, -0.00789] | -0.00834 [-0.01183, -0.00507] | -0.00260 [-0.00781, +0.00000] |
| Final | Mixed | -0.05118 [-0.06658, -0.03736] | +0.01005 [+0.00195, +0.01796] | -0.31380 [-0.36849, -0.26042] |
| Mixed | Final | -0.02550 [-0.03227, -0.01898] | -0.01323 [-0.01844, -0.00858] | -0.00781 [-0.02214, +0.00000] |
| Mixed | Mixed | -0.01806 [-0.02811, -0.00895] | +0.00415 [-0.00172, +0.00947] | -0.08594 [-0.11198, -0.06120] |

### Additional training per fit

| Policy | Device | Mean updates | Mean selector linear MACs | Mean training seconds |
|---|---|---:|---:|---:|
| CE | CPU | 42,055.2 | 110,094,292,129,536 | 512.01 |
| DP | NVIDIA H200 | 1,350.0 | 110,094,291,763,200 | 78.67 |

The largest final MSE change on CPU rescoring was 0.

## Reading the comparisons

Within a start, both CE objectives use the same sampled memory states, with targets recomputed for each schedule. DP weights states by its own policy. A start effect can include changes in the supervised state distribution. A feedback effect alone cannot establish a temporal trade-off. Check early and final errors for opposing changes.

Selector linear multiply–accumulates after B0 match to the nearest supervised pool. Each interval uses 20,000 paired resamples of 32 development families. Each family averages its three siblings and every included seed pair. Intervals condition on the fitted seeds and are unadjusted for multiple comparisons. [Per-family and per-seed details](cross_both_omit.json)
