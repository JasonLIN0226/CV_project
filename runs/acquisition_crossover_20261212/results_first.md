# Does the PushT crossover transfer to a world model trained without cue labels?

[Design](protocol.md) · [Fitted models and per-seed effects](summary_first.json)

Development data only. The 1 seed pair(s) and three siblings are averaged within each of 32 physical families. Paired 95% intervals use 20,000 family draws, conditional on these fits. Intervals are unadjusted. Positive CE − DP favors exact DP. Positive B0 − DP means DP improved upon the untouched supervised start.

Each selector has two historical slots. The world model was trained with access to the full archive and stays frozen. Final and early MSE both average +6 and +12 forecasts. Mixed gives equal weight to the final query and the mean over all earlier queries.

## Clean

The three transfer criteria were not all met. Inconclusive intervals leave transfer unresolved.

### Greedy final MSE

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.466358 | 0.460111 | 0.455752 | +0.004359 [-0.015794, +0.024532] | +0.010606 [-0.009040, +0.030765] | +0.006247 [-0.007239, +0.020369] |
| terminal | mixed | 0.466358 | 0.476245 | 0.481565 | -0.005320 [-0.033844, +0.021444] | -0.015208 [-0.042103, +0.011595] | -0.009887 [-0.027558, +0.007446] |
| mixed | terminal | 0.478691 | 0.463340 | 0.453297 | +0.010043 [-0.005278, +0.029603] | +0.025394 [+0.007989, +0.046162] | +0.015351 [+0.002115, +0.028962] |
| mixed | mixed | 0.478691 | 0.477145 | 0.458849 | +0.018296 [-0.007804, +0.046562] | +0.019842 [+0.000170, +0.041094] | +0.001547 [-0.015870, +0.015890] |

### Changes in the advantage of DP

Every switch goes from final-only to mixed. The interaction measures how the feedback effect differs between the starts.

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | -0.009679 [-0.039934, +0.017786] | +0.033658 [+0.009940, +0.057754] | +0.011989 [-0.002554, +0.026080] |
| Switch feedback after mixed start | +0.008252 [-0.022676, +0.040221] | +0.029085 [-0.003426, +0.060606] | +0.018669 [-0.005769, +0.042835] |
| Switch start for final feedback | +0.005684 [-0.019640, +0.036918] | -0.002811 [-0.021355, +0.015428] | +0.001436 [-0.018496, +0.024433] |
| Switch start for mixed feedback | +0.023616 [-0.013895, +0.061859] | -0.007384 [-0.027943, +0.016439] | +0.008116 [-0.007303, +0.024822] |
| Feedback effect averaged over starts | -0.000713 [-0.025085, +0.023157] | +0.031372 [+0.006444, +0.055254] | +0.015329 [-0.002621, +0.032061] |
| Start effect averaged over feedback schedules | +0.014650 [-0.011990, +0.044346] | -0.005098 [-0.018747, +0.010537] | +0.004776 [-0.010070, +0.022374] |
| Feedback effect at mixed start minus that at final start | +0.017932 [-0.016825, +0.055206] | -0.004572 [-0.033237, +0.023848] | +0.006680 [-0.011332, +0.027099] |

### Does DP improve the combined loss?

| Start | Feedback | Mixed CE − DP | Mixed B0 − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.011356 [-0.001835, +0.025519] | +0.011791 [-0.000658, +0.024584] | +0.018353 [+0.001232, +0.036838] |
| terminal | mixed | +0.023345 [+0.005267, +0.039223] | +0.020713 [+0.003730, +0.036238] | +0.052011 [+0.030150, +0.073935] |
| mixed | terminal | +0.012793 [+0.000982, +0.028051] | +0.010376 [+0.000880, +0.020626] | +0.015542 [-0.001004, +0.035064] |
| mixed | mixed | +0.031462 [+0.015739, +0.049381] | +0.029581 [+0.017968, +0.043192] | +0.044627 [+0.023538, +0.066847] |

### Matched H200 warm and cold fits

Terminal warm DP minus cold DP on final greedy MSE was -0.073101 [-0.106128, -0.041038]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Readouts and added compute

Cue retention is the fraction of greedy terminal pairs that include a marked frame. Only this post-training readout uses annotations. Stochastic MSE averages over the current policy at temperature one. Updates count the listed training phase alone. Times are means across the fitted seeds.

| Arm | Final | Early | Mixed | Stochastic final | Cue kept | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.528853 | 0.840748 | 0.684801 | 0.529788 | 0.906250 | 1350 | 79.2 |
| terminal_B0 | 0.466358 | 0.862128 | 0.664243 | 0.669099 | 0.958333 | 19410 | 39.5 |
| mixed_B0 | 0.478691 | 0.844979 | 0.661835 | 0.668332 | 0.895833 | 19410 | 31.4 |
| terminal_terminal_CE | 0.460111 | 0.867505 | 0.663808 | 0.672115 | 0.958333 | 41906 | 50.5 |
| terminal_terminal_DP | 0.455752 | 0.849151 | 0.652452 | 0.454234 | 1.000000 | 1350 | 79.5 |
| terminal_mixed_CE | 0.476245 | 0.857506 | 0.666876 | 0.677010 | 0.906250 | 41906 | 50.7 |
| terminal_mixed_DP | 0.481565 | 0.805495 | 0.643530 | 0.475353 | 1.000000 | 1350 | 79.9 |
| mixed_terminal_CE | 0.463340 | 0.865163 | 0.664252 | 0.665315 | 0.979167 | 41906 | 51.0 |
| mixed_terminal_DP | 0.453297 | 0.849621 | 0.651459 | 0.453180 | 1.000000 | 1350 | 79.2 |
| mixed_mixed_CE | 0.477145 | 0.850286 | 0.663715 | 0.667428 | 0.833333 | 41906 | 50.9 |
| mixed_mixed_DP | 0.458849 | 0.805659 | 0.632254 | 0.464418 | 0.958333 | 1350 | 79.9 |

## Distractors

The three transfer criteria were not all met. Inconclusive intervals leave transfer unresolved.

### Greedy final MSE

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.490576 | 0.497780 | 0.478541 | +0.019239 [-0.002750, +0.042904] | +0.012035 [-0.014063, +0.034595] | -0.007203 [-0.027808, +0.012150] |
| terminal | mixed | 0.490576 | 0.494586 | 0.475239 | +0.019347 [-0.006857, +0.046988] | +0.015337 [-0.007804, +0.040807] | -0.004010 [-0.025827, +0.017590] |
| mixed | terminal | 0.486341 | 0.481261 | 0.451696 | +0.029564 [-0.001989, +0.061756] | +0.034644 [+0.002590, +0.067536] | +0.005080 [-0.019932, +0.031865] |
| mixed | mixed | 0.486341 | 0.482419 | 0.469941 | +0.012478 [-0.012918, +0.039518] | +0.016399 [-0.012179, +0.045447] | +0.003922 [-0.015452, +0.026938] |

### Changes in the advantage of DP

Every switch goes from final-only to mixed. The interaction measures how the feedback effect differs between the starts.

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | +0.000109 [-0.031252, +0.032920] | +0.004649 [-0.008231, +0.017505] | +0.002379 [-0.015867, +0.020554] |
| Switch feedback after mixed start | -0.017086 [-0.049193, +0.013697] | +0.006566 [-0.004243, +0.018580] | -0.005260 [-0.022831, +0.011356] |
| Switch start for final feedback | +0.010326 [-0.029278, +0.053200] | +0.000518 [-0.012515, +0.012419] | +0.005422 [-0.016165, +0.029696] |
| Switch start for mixed feedback | -0.006869 [-0.046451, +0.031074] | +0.002434 [-0.010140, +0.014924] | -0.002218 [-0.022374, +0.018111] |
| Feedback effect averaged over starts | -0.008489 [-0.025930, +0.008620] | +0.005608 [-0.002499, +0.013790] | -0.001441 [-0.011008, +0.007589] |
| Start effect averaged over feedback schedules | +0.001728 [-0.027975, +0.031365] | +0.001476 [-0.007267, +0.010109] | +0.001602 [-0.013313, +0.017372] |
| Feedback effect at mixed start minus that at final start | -0.017195 [-0.072381, +0.032992] | +0.001916 [-0.015196, +0.020959] | -0.007639 [-0.038692, +0.021214] |

### Does DP improve the combined loss?

| Start | Feedback | Mixed CE − DP | Mixed B0 − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.004421 [-0.007355, +0.016301] | +0.002290 [-0.011023, +0.013380] | -0.010397 [-0.019239, -0.003100] |
| terminal | mixed | +0.006800 [-0.008577, +0.021782] | +0.008326 [-0.003123, +0.020831] | -0.005748 [-0.015984, +0.004056] |
| mixed | terminal | +0.009842 [-0.006421, +0.026151] | +0.011277 [-0.003527, +0.026676] | -0.009880 [-0.021070, -0.000058] |
| mixed | mixed | +0.004582 [-0.009058, +0.019276] | +0.007189 [-0.006765, +0.021579] | -0.003314 [-0.012341, +0.005347] |

### Matched H200 warm and cold fits

Terminal warm DP minus cold DP on final greedy MSE was -0.034744 [-0.060776, -0.007089]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Readouts and added compute

Cue retention is the fraction of greedy terminal pairs that include a marked frame. Only this post-training readout uses annotations. Stochastic MSE averages over the current policy at temperature one. Updates count the listed training phase alone. Times are means across the fitted seeds.

| Arm | Final | Early | Mixed | Stochastic final | Cue kept | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.513285 | 0.828160 | 0.670722 | 0.512368 | 0.854167 | 1350 | 79.2 |
| terminal_B0 | 0.490576 | 0.832563 | 0.661570 | 0.645392 | 0.822917 | 19410 | 38.7 |
| mixed_B0 | 0.486341 | 0.828592 | 0.657466 | 0.648259 | 0.812500 | 19410 | 31.4 |
| terminal_terminal_CE | 0.497780 | 0.829621 | 0.663700 | 0.646161 | 0.843750 | 41906 | 50.8 |
| terminal_terminal_DP | 0.478541 | 0.840018 | 0.659279 | 0.479834 | 0.968750 | 1350 | 79.4 |
| terminal_mixed_CE | 0.494586 | 0.825501 | 0.660044 | 0.646404 | 0.791667 | 41906 | 51.6 |
| terminal_mixed_DP | 0.475239 | 0.831249 | 0.653244 | 0.476214 | 0.979167 | 1350 | 80.1 |
| mixed_terminal_CE | 0.481261 | 0.830803 | 0.656032 | 0.650728 | 0.843750 | 41906 | 51.3 |
| mixed_terminal_DP | 0.451696 | 0.840683 | 0.646190 | 0.453771 | 1.000000 | 1350 | 79.3 |
| mixed_mixed_CE | 0.482419 | 0.827299 | 0.654859 | 0.650329 | 0.739583 | 41906 | 51.7 |
| mixed_mixed_DP | 0.469941 | 0.830613 | 0.650277 | 0.471634 | 0.979167 | 1350 | 80.0 |
