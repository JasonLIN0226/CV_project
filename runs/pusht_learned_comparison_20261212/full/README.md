# PushT learned policies · full

Terminal forecast MSE averages +6 and +12 equally. Lower is better. Negative differences favor the named policy. These are development forecasts. Robot success was never scored here.

The original frozen predictor, two historical slots, four recent frames and 96 episodes agree. Intervals pair 32 families after averaging siblings and matched seeds. They are exploratory, conditional on the fitted seeds, and unadjusted for multiple comparisons. B3 pays for B0 pretraining plus 1,350 updates. Hardware and training costs vary. The imitation row uses a matched target adaptation. The compressor writes synthetic items. [Protocol](../protocol.md)

## Clean

### B3, exact DP · paired seeds 17, 29, 43

| Method | Terminal MSE | B3 minus method [95%] |
|---|---:|---:|
| B3, exact DP | 0.42027 | — |
| L2M-style output imitation | 0.41021 | +0.01006 [+0.00153, +0.01929] |
| PaFu-KV, write-once | 0.41729 | +0.00298 [-0.00133, +0.00863] |
| PaFu-KV, project rescoring | 0.41642 | +0.00385 [-0.00133, +0.01080] |
| Trained auxiliary attention | 0.44185 | -0.02158 [-0.04183, -0.00063] |
| FrameMorrow, I-JEPA | 0.62137 | -0.20110 [-0.24721, -0.15400] |
| FrameMorrow, DINOv2 | 0.62140 | -0.20113 [-0.24721, -0.15402] |
| Compress to Remember, synthetic slots | 0.62198 | -0.20171 [-0.24758, -0.15487] |
| Observed-future supervised | 0.41446 | +0.00581 [+0.00134, +0.01139] |
| B5, one improvement | 0.41757 | +0.00270 [-0.00135, +0.00668] |
| B0, supervised initialization | 0.41719 | +0.00308 [+0.00055, +0.00601] |

### B3, exact DP · paired seeds 17

| Method | Terminal MSE | B3 minus method [95%] |
|---|---:|---:|
| B3, exact DP | 0.42383 | — |
| L2M-style output imitation | 0.41827 | +0.00555 [-0.00676, +0.01897] |
| PaFu-KV, write-once | 0.42406 | -0.00024 [-0.00551, +0.00463] |
| PaFu-KV, project rescoring | 0.42182 | +0.00200 [-0.00410, +0.00831] |
| Trained auxiliary attention | 0.45611 | -0.03228 [-0.05873, -0.00653] |
| FrameMorrow, I-JEPA | 0.62181 | -0.19799 [-0.24492, -0.14927] |
| FrameMorrow, DINOv2 | 0.62191 | -0.19809 [-0.24493, -0.14936] |
| Compress to Remember, synthetic slots | 0.62232 | -0.19850 [-0.24499, -0.15006] |
| Observed-future supervised | 0.42151 | +0.00231 [-0.00078, +0.00572] |
| B5, one improvement | 0.42049 | +0.00334 [-0.00253, +0.00935] |
| B0, supervised initialization | 0.42327 | +0.00056 [-0.00499, +0.00534] |

### Observed-future supervised · paired seeds 17, 29, 43

| Method | Terminal MSE | supervised minus method [95%] |
|---|---:|---:|
| Observed-future supervised | 0.41446 | — |
| L2M-style output imitation | 0.41021 | +0.00425 [-0.00303, +0.01219] |
| PaFu-KV, write-once | 0.41729 | -0.00284 [-0.00707, +0.00050] |
| PaFu-KV, project rescoring | 0.41642 | -0.00196 [-0.00507, +0.00096] |
| Trained auxiliary attention | 0.44185 | -0.02739 [-0.04557, -0.00879] |
| FrameMorrow, I-JEPA | 0.62137 | -0.20691 [-0.25188, -0.16097] |
| FrameMorrow, DINOv2 | 0.62140 | -0.20694 [-0.25195, -0.16095] |
| Compress to Remember, synthetic slots | 0.62198 | -0.20752 [-0.25229, -0.16190] |
| B5, one improvement | 0.41757 | -0.00311 [-0.00890, +0.00177] |

### B5, one improvement · paired seeds 17, 29, 43

| Method | Terminal MSE | one_round minus method [95%] |
|---|---:|---:|
| B5, one improvement | 0.41757 | — |
| L2M-style output imitation | 0.41021 | +0.00736 [-0.00059, +0.01595] |
| PaFu-KV, write-once | 0.41729 | +0.00028 [-0.00309, +0.00391] |
| PaFu-KV, project rescoring | 0.41642 | +0.00115 [-0.00456, +0.00778] |
| Trained auxiliary attention | 0.44185 | -0.02428 [-0.04493, -0.00327] |
| FrameMorrow, I-JEPA | 0.62137 | -0.20380 [-0.25047, -0.15629] |
| FrameMorrow, DINOv2 | 0.62140 | -0.20383 [-0.25051, -0.15626] |
| Compress to Remember, synthetic slots | 0.62198 | -0.20441 [-0.25095, -0.15717] |
| Observed-future supervised | 0.41446 | +0.00311 [-0.00177, +0.00890] |

## Distractors

### B3, exact DP · paired seeds 17, 29, 43

| Method | Terminal MSE | B3 minus method [95%] |
|---|---:|---:|
| B3, exact DP | 0.38747 | — |
| L2M-style output imitation | 0.38316 | +0.00431 [-0.00621, +0.01526] |
| PaFu-KV, write-once | 0.38201 | +0.00546 [-0.00298, +0.01553] |
| PaFu-KV, project rescoring | 0.38794 | -0.00047 [-0.01472, +0.01390] |
| Trained auxiliary attention | 0.41854 | -0.03106 [-0.05335, -0.00758] |
| FrameMorrow, I-JEPA | 0.56888 | -0.18141 [-0.22914, -0.13460] |
| FrameMorrow, DINOv2 | 0.56923 | -0.18176 [-0.22943, -0.13509] |
| Compress to Remember, synthetic slots | 0.56938 | -0.18191 [-0.22955, -0.13520] |
| Observed-future supervised | 0.38968 | -0.00221 [-0.01034, +0.00719] |
| B5, one improvement | 0.38357 | +0.00390 [-0.00362, +0.01196] |
| B0, supervised initialization | 0.38280 | +0.00467 [-0.00194, +0.01139] |

### B3, exact DP · paired seeds 17

| Method | Terminal MSE | B3 minus method [95%] |
|---|---:|---:|
| B3, exact DP | 0.38538 | — |
| L2M-style output imitation | 0.39662 | -0.01124 [-0.02451, +0.00074] |
| PaFu-KV, write-once | 0.38297 | +0.00242 [-0.01030, +0.01636] |
| PaFu-KV, project rescoring | 0.37832 | +0.00706 [-0.00997, +0.02673] |
| Trained auxiliary attention | 0.42283 | -0.03744 [-0.06240, -0.01319] |
| FrameMorrow, I-JEPA | 0.57189 | -0.18651 [-0.23277, -0.13994] |
| FrameMorrow, DINOv2 | 0.57217 | -0.18679 [-0.23304, -0.14063] |
| Compress to Remember, synthetic slots | 0.57253 | -0.18714 [-0.23330, -0.14124] |
| Observed-future supervised | 0.39038 | -0.00500 [-0.01741, +0.00838] |
| B5, one improvement | 0.38623 | -0.00084 [-0.01106, +0.00840] |
| B0, supervised initialization | 0.38979 | -0.00440 [-0.01427, +0.00411] |

### Observed-future supervised · paired seeds 17, 29, 43

| Method | Terminal MSE | supervised minus method [95%] |
|---|---:|---:|
| Observed-future supervised | 0.38968 | — |
| L2M-style output imitation | 0.38316 | +0.00652 [-0.00659, +0.02033] |
| PaFu-KV, write-once | 0.38201 | +0.00767 [-0.00219, +0.01858] |
| PaFu-KV, project rescoring | 0.38794 | +0.00174 [-0.01376, +0.01845] |
| Trained auxiliary attention | 0.41854 | -0.02886 [-0.05094, -0.00763] |
| FrameMorrow, I-JEPA | 0.56888 | -0.17920 [-0.22732, -0.13119] |
| FrameMorrow, DINOv2 | 0.56923 | -0.17955 [-0.22757, -0.13167] |
| Compress to Remember, synthetic slots | 0.56938 | -0.17970 [-0.22778, -0.13183] |
| B5, one improvement | 0.38357 | +0.00611 [-0.00307, +0.01605] |

### B5, one improvement · paired seeds 17, 29, 43

| Method | Terminal MSE | one_round minus method [95%] |
|---|---:|---:|
| B5, one improvement | 0.38357 | — |
| L2M-style output imitation | 0.38316 | +0.00041 [-0.00919, +0.01083] |
| PaFu-KV, write-once | 0.38201 | +0.00156 [-0.00452, +0.00827] |
| PaFu-KV, project rescoring | 0.38794 | -0.00437 [-0.01793, +0.00889] |
| Trained auxiliary attention | 0.41854 | -0.03497 [-0.05394, -0.01637] |
| FrameMorrow, I-JEPA | 0.56888 | -0.18531 [-0.23261, -0.13911] |
| FrameMorrow, DINOv2 | 0.56923 | -0.18566 [-0.23286, -0.13945] |
| Compress to Remember, synthetic slots | 0.56938 | -0.18581 [-0.23306, -0.13966] |
| Observed-future supervised | 0.38968 | -0.00611 [-0.01605, +0.00307] |

