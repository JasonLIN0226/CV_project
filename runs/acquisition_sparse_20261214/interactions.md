# Does visual interference change the sampled-versus-exact gap?

This post hoc comparison uses the [16-path H200 fits and their matched exact controls](baselines.md), with the same mixed training objective. Terminal forecast MSE averages +6 and +12. A negative MSE gap or positive marker-retention gap favors sampled RL. Each entry is sampled minus exact within the given start. The last column subtracts these gaps across starts.

Duration compares a static hold with the native history. Interference compares changing distractors with a static hold of exactly the same length. For example, the interference contrast is the change in sampled MSE when the extra images vary, minus the same change for exact DP.

## Final MSE

| Condition | Random start | Supervised start | Random minus supervised |
|---|---:|---:|---:|
| native | -0.00391 [-0.01743, +0.00833] | +0.01350 [-0.00387, +0.03184] | -0.01741 [-0.04308, +0.00667] |
| static +192 | -0.00667 [-0.02061, +0.00600] | +0.00901 [-0.00895, +0.02734] | -0.01568 [-0.04068, +0.00785] |
| dynamic +192 | -0.02153 [-0.03911, -0.00560] | +0.00733 [-0.00828, +0.02369] | -0.02887 [-0.05538, -0.00435] |
| duration +192 | -0.00276 [-0.01111, +0.00438] | -0.00449 [-0.00831, -0.00107] | +0.00174 [-0.00701, +0.00927] |
| interference +192 | -0.01487 [-0.02580, -0.00395] | -0.00168 [-0.00884, +0.00548] | -0.01319 [-0.02659, +0.00073] |
| static +64 | -0.00706 [-0.02132, +0.00585] | +0.01158 [-0.00610, +0.03040] | -0.01864 [-0.04509, +0.00577] |
| dynamic +64 | -0.01682 [-0.03153, -0.00317] | +0.01093 [-0.00404, +0.02727] | -0.02775 [-0.04996, -0.00651] |
| duration +64 | -0.00315 [-0.01116, +0.00309] | -0.00192 [-0.00499, +0.00109] | -0.00123 [-0.00949, +0.00553] |
| interference +64 | -0.00976 [-0.02309, +0.00210] | -0.00065 [-0.00640, +0.00574] | -0.00911 [-0.02398, +0.00456] |

## Marker retained, percentage points

| Condition | Random start | Supervised start | Random minus supervised |
|---|---:|---:|---:|
| native | +1.0 [-2.8, +4.5] | +1.0 [-0.7, +2.8] | +0.0 [-4.2, +4.2] |
| static +192 | +1.4 [-3.1, +5.9] | +0.7 [-1.0, +2.4] | +0.7 [-4.2, +5.6] |
| dynamic +192 | +13.5 [+6.9, +20.8] | +1.7 [-0.7, +4.5] | +11.8 [+4.9, +18.8] |
| duration +192 | +0.3 [-2.8, +3.5] | -0.3 [-1.0, +0.0] | +0.7 [-2.4, +3.8] |
| interference +192 | +12.2 [+6.6, +18.4] | +1.0 [-0.7, +3.5] | +11.1 [+5.2, +17.0] |
| static +64 | +1.4 [-3.1, +5.9] | +0.7 [-1.0, +2.4] | +0.7 [-4.2, +5.6] |
| dynamic +64 | +7.3 [+2.1, +12.8] | +1.7 [-0.3, +4.2] | +5.6 [-0.0, +11.5] |
| duration +64 | +0.3 [-2.8, +3.5] | -0.3 [-1.0, +0.0] | +0.7 [-2.4, +3.8] |
| interference +64 | +5.9 [+1.0, +11.1] | +1.0 [+0.0, +2.8] | +4.9 [+0.0, +9.7] |

Each contrast is formed on paired histories before averaging siblings and the same three fitted seeds within family. Percentile intervals use 20,000 draws of 32 families at seed 65433. These conditional intervals do not include uncertainty from refitting, and do not adjust for multiple comparisons. All comparisons reuse public development episodes.
