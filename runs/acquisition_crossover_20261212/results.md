# Does the PushT crossover transfer to a world model trained without cue labels?

[Design](protocol.md) · [Fitted models and per-seed effects](summary.json)

Development data only. The 3 seed pair(s) and three siblings are averaged within each of 32 physical families. Paired 95% intervals use 20,000 family draws, conditional on these fits. Intervals are unadjusted. Positive CE − DP favors exact DP. Positive B0 − DP means DP improved upon the untouched supervised start.

Each selector has two historical slots. The world model was trained with access to the full archive and stays frozen. Final and early MSE both average +6 and +12 forecasts. Mixed gives equal weight to the final query and the mean over all earlier queries.

## Clean

The three transfer criteria were not all met. Inconclusive intervals leave transfer unresolved.

### Greedy final MSE

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.458160 | 0.454552 | 0.451095 | +0.003457 [-0.004603, +0.011525] | +0.007065 [-0.001872, +0.015678] | +0.003608 [-0.004419, +0.011041] |
| terminal | mixed | 0.458160 | 0.469965 | 0.483081 | -0.013116 [-0.028224, +0.001793] | -0.024921 [-0.040444, -0.008549] | -0.011805 [-0.022143, -0.001652] |
| mixed | terminal | 0.472969 | 0.453766 | 0.448144 | +0.005622 [-0.007534, +0.019057] | +0.024825 [+0.013603, +0.035643] | +0.019203 [+0.006243, +0.032874] |
| mixed | mixed | 0.472969 | 0.477419 | 0.472968 | +0.004451 [-0.011370, +0.020988] | +0.000001 [-0.012735, +0.013035] | -0.004450 [-0.013267, +0.004124] |

### Changes in the advantage of DP

Every switch goes from final-only to mixed. The interaction measures how the feedback effect differs between the starts.

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | -0.016573 [-0.035779, +0.002282] | +0.031968 [+0.015281, +0.046681] | +0.007698 [-0.004643, +0.019329] |
| Switch feedback after mixed start | -0.001171 [-0.023818, +0.020929] | +0.034345 [+0.015576, +0.050570] | +0.016587 [+0.004607, +0.028262] |
| Switch start for final feedback | +0.002165 [-0.011315, +0.016188] | -0.002866 [-0.010358, +0.004775] | -0.000350 [-0.009296, +0.008591] |
| Switch start for mixed feedback | +0.017567 [-0.001319, +0.035187] | -0.000489 [-0.016999, +0.017807] | +0.008539 [-0.002816, +0.019639] |
| Feedback effect averaged over starts | -0.008872 [-0.026300, +0.008430] | +0.033156 [+0.019395, +0.045524] | +0.012142 [+0.002533, +0.021868] |
| Start effect averaged over feedback schedules | +0.009866 [-0.001754, +0.021715] | -0.001677 [-0.009866, +0.007187] | +0.004094 [-0.002903, +0.011696] |
| Feedback effect at mixed start minus that at final start | +0.015402 [-0.007050, +0.037609] | +0.002376 [-0.017560, +0.023975] | +0.008889 [-0.004994, +0.023267] |

### Does DP improve the combined loss?

| Start | Feedback | Mixed CE − DP | Mixed B0 − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.006901 [-0.000133, +0.014905] | +0.007144 [+0.000654, +0.014338] | +0.010346 [+0.001373, +0.020860] |
| terminal | mixed | +0.014599 [+0.006434, +0.022942] | +0.021244 [+0.010119, +0.032934] | +0.042314 [+0.031389, +0.053075] |
| mixed | terminal | +0.006551 [-0.001928, +0.015546] | -0.001301 [-0.007681, +0.004954] | +0.007480 [-0.001356, +0.016915] |
| mixed | mixed | +0.023138 [+0.013086, +0.033689] | +0.017524 [+0.009872, +0.025146] | +0.041825 [+0.026385, +0.055763] |

### Matched H200 warm and cold fits

Terminal warm DP minus cold DP on final greedy MSE was -0.084575 [-0.106255, -0.062464]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Readouts and added compute

Cue retention is the fraction of greedy terminal pairs that include a marked frame. Only this post-training readout uses annotations. Stochastic MSE averages over the current policy at temperature one. Updates count the listed training phase alone. Times are means across the fitted seeds.

| Arm | Final | Early | Mixed | Stochastic final | Cue kept | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.535670 | 0.836039 | 0.685854 | 0.536686 | 0.857639 | 1350 | 79.2 |
| terminal_B0 | 0.458160 | 0.869988 | 0.664074 | 0.652183 | 0.986111 | 19410, 19440 | 38.9 |
| mixed_B0 | 0.472969 | 0.835935 | 0.654452 | 0.659295 | 0.847222 | 19410, 19440 | 31.5 |
| terminal_terminal_CE | 0.454552 | 0.873111 | 0.663831 | 0.654125 | 0.986111 | 41906, 42059 | 50.4 |
| terminal_terminal_DP | 0.451095 | 0.862765 | 0.656930 | 0.448512 | 1.000000 | 1350 | 79.4 |
| terminal_mixed_CE | 0.469965 | 0.844893 | 0.657429 | 0.659493 | 0.861111 | 41906, 42059 | 51.2 |
| terminal_mixed_DP | 0.483081 | 0.802579 | 0.642830 | 0.480221 | 0.993056 | 1350 | 80.0 |
| mixed_terminal_CE | 0.453766 | 0.870842 | 0.662304 | 0.653116 | 0.986111 | 41906, 42059 | 51.3 |
| mixed_terminal_DP | 0.448144 | 0.863361 | 0.655753 | 0.449153 | 1.000000 | 1350 | 79.2 |
| mixed_mixed_CE | 0.477419 | 0.842713 | 0.660066 | 0.655786 | 0.822917 | 41906, 42059 | 51.1 |
| mixed_mixed_DP | 0.472968 | 0.800888 | 0.636928 | 0.473016 | 0.930556 | 1350 | 79.9 |

## Distractors

The three transfer criteria were not all met. Inconclusive intervals leave transfer unresolved.

### Greedy final MSE

| Start | Feedback | B0 | CE | DP | CE − DP [95%] | B0 − DP [95%] | B0 − CE [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| terminal | terminal | 0.494881 | 0.484923 | 0.471700 | +0.013223 [+0.002447, +0.024733] | +0.023181 [+0.007247, +0.040331] | +0.009958 [-0.003792, +0.023885] |
| terminal | mixed | 0.494881 | 0.496999 | 0.479719 | +0.017280 [+0.001678, +0.032433] | +0.015162 [-0.000125, +0.031210] | -0.002117 [-0.016454, +0.011821] |
| mixed | terminal | 0.486191 | 0.475741 | 0.466893 | +0.008848 [-0.004832, +0.022622] | +0.019298 [+0.000404, +0.039773] | +0.010450 [-0.004757, +0.025786] |
| mixed | mixed | 0.486191 | 0.488889 | 0.477243 | +0.011646 [-0.003305, +0.028180] | +0.008949 [-0.008959, +0.028674] | -0.002698 [-0.012076, +0.007737] |

### Changes in the advantage of DP

Every switch goes from final-only to mixed. The interaction measures how the feedback effect differs between the starts.

| Contrast | Final | Early | Mixed |
|---|---:|---:|---:|
| Switch feedback after final start | +0.004056 [-0.010526, +0.019580] | -0.002221 [-0.008014, +0.003127] | +0.000918 [-0.006211, +0.008526] |
| Switch feedback after mixed start | +0.002798 [-0.013274, +0.019780] | +0.004192 [-0.001480, +0.010290] | +0.003495 [-0.004961, +0.012549] |
| Switch start for final feedback | -0.004375 [-0.021077, +0.011187] | -0.007485 [-0.013504, -0.001993] | -0.005930 [-0.014733, +0.002590] |
| Switch start for mixed feedback | -0.005633 [-0.025982, +0.014570] | -0.001072 [-0.006565, +0.004336] | -0.003353 [-0.013703, +0.006925] |
| Feedback effect averaged over starts | +0.003427 [-0.006845, +0.013659] | +0.000986 [-0.004009, +0.005646] | +0.002206 [-0.002933, +0.007473] |
| Start effect averaged over feedback schedules | -0.005004 [-0.019125, +0.008482] | -0.004278 [-0.009193, +0.000155] | -0.004641 [-0.011943, +0.002487] |
| Feedback effect at mixed start minus that at final start | -0.001258 [-0.025369, +0.022928] | +0.006413 [+0.000410, +0.012701] | +0.002577 [-0.009849, +0.015059] |

### Does DP improve the combined loss?

| Start | Feedback | Mixed CE − DP | Mixed B0 − DP | Early CE − DP |
|---|---|---:|---:|---:|
| terminal | terminal | +0.005868 [+0.000337, +0.011660] | +0.011345 [+0.003090, +0.020331] | -0.001487 [-0.005746, +0.002977] |
| terminal | mixed | +0.006786 [-0.000988, +0.014401] | +0.008886 [+0.000752, +0.017386] | -0.003708 [-0.008008, +0.000386] |
| mixed | terminal | -0.000062 [-0.007343, +0.006876] | +0.003850 [-0.005506, +0.013604] | -0.008971 [-0.015097, -0.003864] |
| mixed | mixed | +0.003433 [-0.004236, +0.012257] | +0.002869 [-0.007050, +0.013863] | -0.004779 [-0.012083, +0.001443] |

### Matched H200 warm and cold fits

Terminal warm DP minus cold DP on final greedy MSE was -0.033493 [-0.050524, -0.017461]. Both used 1,350 DP steps. Warm DP received additional supervised pretraining.

### Readouts and added compute

Cue retention is the fraction of greedy terminal pairs that include a marked frame. Only this post-training readout uses annotations. Stochastic MSE averages over the current policy at temperature one. Updates count the listed training phase alone. Times are means across the fitted seeds.

| Arm | Final | Early | Mixed | Stochastic final | Cue kept | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold_DP | 0.505193 | 0.826813 | 0.666003 | 0.504973 | 0.930556 | 1350 | 79.2 |
| terminal_B0 | 0.494881 | 0.835349 | 0.665115 | 0.628227 | 0.833333 | 19410, 19440 | 39.2 |
| mixed_B0 | 0.486191 | 0.827333 | 0.656762 | 0.629443 | 0.781250 | 19410, 19440 | 30.9 |
| terminal_terminal_CE | 0.484923 | 0.834353 | 0.659638 | 0.627217 | 0.850694 | 41906, 42059 | 49.8 |
| terminal_terminal_DP | 0.471700 | 0.835840 | 0.653770 | 0.472782 | 0.965278 | 1350 | 79.3 |
| terminal_mixed_CE | 0.496999 | 0.829032 | 0.663015 | 0.628649 | 0.750000 | 41906, 42059 | 50.4 |
| terminal_mixed_DP | 0.479719 | 0.832740 | 0.656229 | 0.478148 | 0.968750 | 1350 | 80.0 |
| mixed_terminal_CE | 0.475741 | 0.829960 | 0.652850 | 0.629356 | 0.809028 | 41906, 42059 | 50.4 |
| mixed_terminal_DP | 0.466893 | 0.838931 | 0.652912 | 0.466707 | 0.979167 | 1350 | 79.2 |
| mixed_mixed_CE | 0.488889 | 0.825764 | 0.657326 | 0.628459 | 0.750000 | 41906, 42059 | 50.7 |
| mixed_mixed_DP | 0.477243 | 0.830543 | 0.653893 | 0.475226 | 0.968750 | 1350 | 80.0 |
