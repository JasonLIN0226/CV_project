# Does the PushT crossover transfer to a world model trained without cue labels?

[Design](protocol.md) · [Fitted models and per-seed effects](summary_interim.json)

Development data only. The 2 seed pair(s) and three siblings are averaged within each of 32 physical families. Paired 95% intervals use 20,000 family draws, conditional on these fits. Intervals are unadjusted. Positive CE − DP favors exact DP. Positive B0 − DP means DP improved upon the untouched supervised start.

Each selector has two historical slots. The world model was trained with access to the full archive and stays frozen. Final and early MSE both average +6 and +12 forecasts. Mixed gives equal weight to the final query and the mean over all earlier queries.

## Clean

The three transfer criteria were not all met. Inconclusive intervals leave transfer unresolved.

### Greedy final MSE

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.467742 | 0.464792 | 0.460538 | +0.004254 [-0.008912, +0.018032] | +0.007205 [-0.002581, +0.016837] | +0.002951 [-0.008210, +0.013218] |
| terminal | mixed | 0.467742 | 0.477426 | 0.489029 | -0.011603 [-0.031542, +0.008845] | -0.021286 [-0.041610, -0.000704] | -0.009684 [-0.021799, +0.002398] |
| mixed | terminal | 0.484307 | 0.467293 | 0.454135 | +0.013158 [+0.000017, +0.028967] | +0.030172 [+0.016225, +0.047082] | +0.017014 [-0.000099, +0.035518] |
| mixed | mixed | 0.484307 | 0.489118 | 0.468387 | +0.020732 [+0.002237, +0.040380] | +0.015921 [+0.001863, +0.031236] | -0.004811 [-0.017479, +0.005752] |

### Changes in the advantage of DP

Every switch goes from final-only to mixed. The interaction measures how the feedback effect differs between the starts.

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | -0.015857 [-0.042929, +0.009328] | +0.021283 [+0.005642, +0.036486] | +0.002713 [-0.013574, +0.016871] |
| Switch feedback after mixed start | +0.007574 [-0.017165, +0.032327] | +0.020223 [-0.000115, +0.039465] | +0.013898 [-0.000405, +0.027819] |
| Switch start for final feedback | +0.008903 [-0.010242, +0.029903] | -0.000875 [-0.011749, +0.009785] | +0.004014 [-0.009282, +0.017523] |
| Switch start for mixed feedback | +0.032334 [+0.008731, +0.054467] | -0.001935 [-0.019054, +0.016022] | +0.015200 [+0.003329, +0.027262] |
| Feedback effect averaged over starts | -0.004141 [-0.024987, +0.017164] | +0.020753 [+0.006255, +0.034692] | +0.008306 [-0.003443, +0.019500] |
| Start effect averaged over feedback schedules | +0.020619 [+0.004932, +0.037002] | -0.001405 [-0.010837, +0.009153] | +0.009607 [+0.001285, +0.018837] |
| Feedback effect at mixed start minus that at final start | +0.023431 [-0.004890, +0.052877] | -0.001060 [-0.022626, +0.019947] | +0.011185 [-0.006203, +0.030267] |

### Does DP improve the combined loss?

| Start | Feedback | Mixed CE − DP | Mixed B0 − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.009877 [+0.000324, +0.021015] | +0.010350 [+0.003446, +0.018523] | +0.015501 [+0.003980, +0.028554] |
| terminal | mixed | +0.012590 [+0.002952, +0.022342] | +0.020239 [+0.007970, +0.032683] | +0.036783 [+0.026083, +0.047609] |
| mixed | terminal | +0.013891 [+0.004557, +0.025179] | +0.005371 [-0.003318, +0.014900] | +0.014625 [+0.003689, +0.026395] |
| mixed | mixed | +0.027790 [+0.016953, +0.039539] | +0.021065 [+0.013477, +0.028876] | +0.034848 [+0.018995, +0.050213] |

### Matched H200 warm and cold fits

Terminal warm DP minus cold DP on final greedy MSE was -0.071730 [-0.094647, -0.048193]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Readouts and added compute

Cue retention is the fraction of greedy terminal pairs that include a marked frame. Only this post-training readout uses annotations. Stochastic MSE averages over the current policy at temperature one. Updates count the listed training phase alone. Times are means across the fitted seeds.

| Arm | Final | Early | Mixed | Stochastic final | Cue kept | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.532268 | 0.848719 | 0.690493 | 0.532677 | 0.875000 | 1350 | 79.2 |
| terminal_B0 | 0.467742 | 0.874842 | 0.671292 | 0.655028 | 0.979167 | 19410, 19440 | 38.2 |
| mixed_B0 | 0.484307 | 0.841017 | 0.662662 | 0.662233 | 0.854167 | 19410, 19440 | 31.5 |
| terminal_terminal_CE | 0.464792 | 0.876847 | 0.670820 | 0.659185 | 0.979167 | 41906, 42059 | 50.5 |
| terminal_terminal_DP | 0.460538 | 0.861347 | 0.660942 | 0.459304 | 1.000000 | 1350 | 79.4 |
| terminal_mixed_CE | 0.477426 | 0.849861 | 0.663643 | 0.666793 | 0.869792 | 41906, 42059 | 51.2 |
| terminal_mixed_DP | 0.489029 | 0.813077 | 0.651053 | 0.485299 | 0.989583 | 1350 | 79.9 |
| mixed_terminal_CE | 0.467293 | 0.875072 | 0.671182 | 0.655460 | 0.984375 | 41906, 42059 | 51.1 |
| mixed_terminal_DP | 0.454135 | 0.860447 | 0.657291 | 0.455210 | 1.000000 | 1350 | 79.2 |
| mixed_mixed_CE | 0.489118 | 0.849655 | 0.669387 | 0.661144 | 0.812500 | 41906, 42059 | 51.2 |
| mixed_mixed_DP | 0.468387 | 0.814807 | 0.641597 | 0.471518 | 0.947917 | 1350 | 79.9 |

## Distractors

The three transfer criteria were not all met. Inconclusive intervals leave transfer unresolved.

### Greedy final MSE

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.496913 | 0.487703 | 0.476063 | +0.011640 [-0.001274, +0.025778] | +0.020851 [-0.001120, +0.043823] | +0.009211 [-0.007107, +0.026116] |
| terminal | mixed | 0.496913 | 0.501989 | 0.474869 | +0.027121 [+0.006433, +0.047649] | +0.022045 [+0.000600, +0.044094] | -0.005076 [-0.021222, +0.011189] |
| mixed | terminal | 0.487828 | 0.483410 | 0.463310 | +0.020101 [+0.001104, +0.039555] | +0.024518 [+0.001587, +0.048186] | +0.004417 [-0.014071, +0.022809] |
| mixed | mixed | 0.487828 | 0.486630 | 0.476075 | +0.010555 [-0.011839, +0.038390] | +0.011753 [-0.011509, +0.037478] | +0.001198 [-0.011540, +0.015440] |

### Changes in the advantage of DP

Every switch goes from final-only to mixed. The interaction measures how the feedback effect differs between the starts.

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | +0.015481 [-0.004392, +0.037020] | -0.000393 [-0.008883, +0.008211] | +0.007544 [-0.002498, +0.018199] |
| Switch feedback after mixed start | -0.009546 [-0.031334, +0.012961] | +0.004851 [-0.002734, +0.012357] | -0.002348 [-0.013609, +0.009672] |
| Switch start for final feedback | +0.008461 [-0.012644, +0.030555] | -0.007177 [-0.015294, +0.000211] | +0.000642 [-0.011143, +0.013262] |
| Switch start for mixed feedback | -0.016566 [-0.046032, +0.012964] | -0.001933 [-0.007743, +0.003921] | -0.009250 [-0.023986, +0.005453] |
| Feedback effect averaged over starts | +0.002967 [-0.010100, +0.016287] | +0.002229 [-0.004303, +0.008848] | +0.002598 [-0.003760, +0.009635] |
| Start effect averaged over feedback schedules | -0.004053 [-0.023716, +0.015287] | -0.004555 [-0.009714, +0.000241] | -0.004304 [-0.014553, +0.005825] |
| Feedback effect at mixed start minus that at final start | -0.025027 [-0.059590, +0.007831] | +0.005244 [-0.003883, +0.015064] | -0.009891 [-0.027892, +0.007136] |

### Does DP improve the combined loss?

| Start | Feedback | Mixed CE − DP | Mixed B0 − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.004319 [-0.002387, +0.011325] | +0.009311 [-0.002646, +0.021892] | -0.003003 [-0.008075, +0.001820] |
| terminal | mixed | +0.011863 [+0.001439, +0.022315] | +0.011667 [+0.001062, +0.022746] | -0.003395 [-0.009238, +0.002211] |
| mixed | terminal | +0.004960 [-0.004953, +0.014974] | +0.005962 [-0.004508, +0.016603] | -0.010180 [-0.017635, -0.003832] |
| mixed | mixed | +0.002613 [-0.009046, +0.016844] | +0.004404 [-0.007278, +0.016912] | -0.005329 [-0.012145, +0.000964] |

### Matched H200 warm and cold fits

Terminal warm DP minus cold DP on final greedy MSE was -0.031448 [-0.049301, -0.013492]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Readouts and added compute

Cue retention is the fraction of greedy terminal pairs that include a marked frame. Only this post-training readout uses annotations. Stochastic MSE averages over the current policy at temperature one. Updates count the listed training phase alone. Times are means across the fitted seeds.

| Arm | Final | Early | Mixed | Stochastic final | Cue kept | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.507511 | 0.827946 | 0.667728 | 0.507042 | 0.921875 | 1350 | 79.2 |
| terminal_B0 | 0.496913 | 0.833669 | 0.665291 | 0.636493 | 0.822917 | 19410, 19440 | 39.5 |
| mixed_B0 | 0.487828 | 0.827291 | 0.657559 | 0.636499 | 0.802083 | 19410, 19440 | 30.9 |
| terminal_terminal_CE | 0.487703 | 0.832895 | 0.660299 | 0.635001 | 0.843750 | 41906, 42059 | 50.0 |
| terminal_terminal_DP | 0.476063 | 0.835897 | 0.655980 | 0.475837 | 0.958333 | 1350 | 79.3 |
| terminal_mixed_CE | 0.501989 | 0.828983 | 0.665486 | 0.636433 | 0.744792 | 41906, 42059 | 50.7 |
| terminal_mixed_DP | 0.474869 | 0.832379 | 0.653624 | 0.475688 | 0.958333 | 1350 | 80.0 |
| mixed_terminal_CE | 0.483410 | 0.829706 | 0.656558 | 0.638392 | 0.817708 | 41906, 42059 | 50.7 |
| mixed_terminal_DP | 0.463310 | 0.839886 | 0.651598 | 0.463930 | 0.968750 | 1350 | 79.2 |
| mixed_mixed_CE | 0.486630 | 0.824908 | 0.655769 | 0.637845 | 0.734375 | 41906, 42059 | 50.7 |
| mixed_mixed_DP | 0.476075 | 0.830236 | 0.653156 | 0.474703 | 0.963542 | 1350 | 79.9 |
