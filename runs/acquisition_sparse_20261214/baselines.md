# Learned PushT memory controls under longer delays

[Design](baselines_plan.md) · [Original controls](../acquisition_learned_20261213/protocol.md) · [Stationary replay](hold_plan.md) · [Changing distractors](changes_plan.md)

All policies use the same frozen A6 forecast model for each fitted pair. MSE is measured at the last query across 5,120 standardized features. The mean gives equal weight to +6 and +12. A hit means either historical slot contains one of the three original marker frames.

Mixed training gives half the weight to the final query and splits the remainder equally across earlier queries. Terminal training uses only the last query.

## Primary comparison on distractors with 192 changing decisions

Each row subtracts the second policy from the first. Negative MSE favors the first. Positive hit differences favor the first in percentage points. Intervals are paired 95% estimates.

| First | Second | Mean MSE | +6 | +12 | Hit, pp |
|---|---|---:|---:|---:|---:|
| Supervised start, sparse 16 | Mixed start, imitation mixed | +0.00891 [-0.00962, +0.02831] | +0.00805 [-0.00747, +0.02392] | +0.00977 [-0.01600, +0.03663] | -1.0 [-3.1, +0.7] |
| Random start, sparse 16 | Random, imitation mixed | -0.01228 [-0.02768, +0.00246] | -0.00043 [-0.01310, +0.01282] | -0.02412 [-0.04584, -0.00358] | +12.5 [+5.9, +19.8] |
| Supervised start, sparse 4 | Mixed start, imitation mixed | -0.00160 [-0.01625, +0.01322] | +0.00074 [-0.01205, +0.01327] | -0.00394 [-0.02243, +0.01462] | -2.8 [-5.6, +0.0] |
| Random start, sparse 4 (CPU) | Random, imitation mixed | -0.00816 [-0.02222, +0.00714] | -0.00201 [-0.01316, +0.00906] | -0.01431 [-0.03493, +0.00838] | +9.4 [+2.1, +16.7] |
| Supervised start, sparse 4 (CPU) | Mixed start, imitation mixed | -0.00085 [-0.01671, +0.01574] | -0.00228 [-0.01815, +0.01324] | +0.00057 [-0.01891, +0.02181] | -1.0 [-2.4, +0.3] |
| Random, exact DP mixed | Random, imitation mixed | +0.00926 [-0.00917, +0.02888] | +0.00782 [-0.00701, +0.02414] | +0.01070 [-0.01437, +0.03754] | -1.0 [-9.7, +7.3] |
| Mixed start, exact DP mixed | Mixed start, imitation mixed | +0.00157 [-0.00966, +0.01238] | -0.00061 [-0.01011, +0.00802] | +0.00375 [-0.01326, +0.01987] | -2.8 [-5.6, -0.3] |
| Supervised start, sparse 16 | PaFu-KV write once | -0.01515 [-0.03121, +0.00126] | -0.00377 [-0.01946, +0.01116] | -0.02653 [-0.04941, -0.00216] | -2.4 [-4.9, -0.7] |
| Supervised start, sparse 16 | PaFu-KV rescore | -0.01798 [-0.03500, -0.00134] | -0.00421 [-0.01982, +0.01045] | -0.03176 [-0.05796, -0.00524] | +0.3 [-2.4, +3.1] |
| Random start, sparse 16 | PaFu-KV write once | -0.00095 [-0.01126, +0.00993] | +0.00562 [-0.00184, +0.01340] | -0.00751 [-0.02290, +0.00822] | -6.6 [-11.5, -2.4] |
| Random start, sparse 16 | PaFu-KV rescore | -0.00378 [-0.01535, +0.00807] | +0.00518 [-0.00298, +0.01350] | -0.01274 [-0.03125, +0.00591] | -3.8 [-7.6, -0.7] |
| Supervised start, sparse 4 | PaFu-KV write once | -0.02566 [-0.04181, -0.00954] | -0.01108 [-0.02548, +0.00190] | -0.04023 [-0.06492, -0.01447] | -4.2 [-6.9, -1.7] |
| Supervised start, sparse 4 | PaFu-KV rescore | -0.02849 [-0.04706, -0.00982] | -0.01152 [-0.02677, +0.00221] | -0.04546 [-0.07495, -0.01473] | -1.4 [-4.9, +2.1] |
| Random start, sparse 4 (CPU) | PaFu-KV write once | +0.00317 [-0.00796, +0.01523] | +0.00404 [-0.00819, +0.01550] | +0.00230 [-0.01300, +0.01858] | -9.7 [-15.3, -4.9] |
| Random start, sparse 4 (CPU) | PaFu-KV rescore | +0.00033 [-0.01155, +0.01221] | +0.00360 [-0.00963, +0.01606] | -0.00294 [-0.01981, +0.01317] | -6.9 [-12.5, -2.1] |
| Supervised start, sparse 4 (CPU) | PaFu-KV write once | -0.02491 [-0.04136, -0.00739] | -0.01410 [-0.02848, -0.00056] | -0.03572 [-0.06028, -0.00956] | -2.4 [-4.9, -0.7] |
| Supervised start, sparse 4 (CPU) | PaFu-KV rescore | -0.02774 [-0.04538, -0.00933] | -0.01453 [-0.02993, -0.00052] | -0.04095 [-0.06705, -0.01329] | +0.3 [-2.1, +2.8] |

Random and mixed starts are matched by the initial weight hash within each imitation contrast. The mixed start had already seen observed-future supervision. Only the two exact DP versus mixed imitation rows isolate the supervision target. The sparse comparisons also vary the gradient estimator. CPU sparse training additionally differs in hardware from H200 DP. All deployments here use CPU.

Imitation matches the full-prefix forecast under the shared router and exact DP. It tests the L2M-style output target without native feature matching. The two PaFu-KV adaptations use visual salience heads trained by a separate attention teacher. They differ in inputs, capacity and training cost. Write-once retains two extra scores, while rescoring uses ages. The common router also reads causal actions.

## Clean

### Matched-start differences in terminal mean MSE

| First | Second | Native | Stationary +64 | Stationary +192 |
|---|---|---:|---:|---:|
| Supervised start, sparse 16 | Mixed start, imitation mixed | +0.01785 [+0.00795, +0.02802] | +0.01759 [+0.00796, +0.02759] | +0.01637 [+0.00641, +0.02664] |
| Random start, sparse 16 | Random, imitation mixed | +0.09389 [+0.06803, +0.11957] | +0.09315 [+0.06705, +0.11916] | +0.09129 [+0.06440, +0.11772] |
| Supervised start, sparse 4 | Mixed start, imitation mixed | +0.02162 [+0.01065, +0.03237] | +0.02171 [+0.01097, +0.03229] | +0.02230 [+0.01254, +0.03201] |
| Random start, sparse 4 (CPU) | Random, imitation mixed | +0.06264 [+0.04465, +0.08044] | +0.06181 [+0.04334, +0.07990] | +0.06040 [+0.04099, +0.07908] |
| Supervised start, sparse 4 (CPU) | Mixed start, imitation mixed | +0.02782 [+0.01516, +0.04136] | +0.02504 [+0.01289, +0.03774] | +0.01999 [+0.00967, +0.03061] |
| Random, exact DP mixed | Random, imitation mixed | +0.10997 [+0.08501, +0.13408] | +0.10902 [+0.08367, +0.13363] | +0.10578 [+0.07945, +0.13137] |
| Mixed start, exact DP mixed | Mixed start, imitation mixed | +0.02559 [+0.01356, +0.03725] | +0.02126 [+0.00960, +0.03284] | +0.01816 [+0.00754, +0.02865] |

### Native

| Policy | +6 | +12 | Mean | Hit % |
|---|---:|---:|---:|---:|
| Recent only | 0.43398 | 0.79695 | 0.61547 | — |
| FIFO | 0.45409 | 0.89680 | 0.67544 | 0.0 |
| Visual diversity | 0.35117 | 0.57105 | 0.46111 | 95.8 |
| Known marker pair | 0.40258 | 0.72019 | 0.56138 | 100.0 |
| Same pair, original age | 0.40258 | 0.72019 | 0.56138 | 100.0 |
| Supervised start | 0.35210 | 0.59384 | 0.47297 | 84.7 |
| Continued supervision | 0.35353 | 0.60130 | 0.47742 | 82.3 |
| Mixed start, exact DP mixed | 0.34708 | 0.59885 | 0.47297 | 93.1 |
| Random, exact DP mixed | 0.39695 | 0.70961 | 0.55328 | 87.5 |
| Random, exact DP terminal | 0.38449 | 0.68685 | 0.53567 | 85.8 |
| Supervised start, table 16 | 0.34580 | 0.58904 | 0.46742 | 94.8 |
| Random start, table 16 | 0.39109 | 0.69494 | 0.54302 | 86.8 |
| Supervised start, sparse 16 | 0.34710 | 0.58336 | 0.46523 | 96.2 |
| Random start, sparse 16 | 0.38989 | 0.68449 | 0.53719 | 88.9 |
| Supervised start, sparse 4 | 0.35343 | 0.58458 | 0.46901 | 94.8 |
| Random start, sparse 4 (CPU) | 0.37479 | 0.63710 | 0.50595 | 92.0 |
| Supervised start, sparse 4 (CPU) | 0.35404 | 0.59637 | 0.47521 | 94.4 |
| Random, imitation terminal | 0.39172 | 0.69304 | 0.54238 | 81.6 |
| Random, imitation mixed | 0.33827 | 0.54834 | 0.44330 | 100.0 |
| Terminal start, imitation terminal | 0.34518 | 0.55642 | 0.45080 | 100.0 |
| Terminal start, imitation mixed | 0.34316 | 0.55041 | 0.44679 | 100.0 |
| Mixed start, imitation terminal | 0.34172 | 0.54874 | 0.44523 | 100.0 |
| Mixed start, imitation mixed | 0.34322 | 0.55155 | 0.44738 | 100.0 |
| PaFu-KV write once | 0.40144 | 0.72130 | 0.56137 | 100.0 |
| PaFu-KV rescore | 0.40301 | 0.71354 | 0.55828 | 85.8 |

### Stationary +64

| Policy | +6 | +12 | Mean | Hit % | Mean MSE, stationary minus native | Hit change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Recent only | 0.43398 | 0.79695 | 0.61547 | — | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.45409 | 0.89680 | 0.67544 | 0.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Visual diversity | 0.35163 | 0.57500 | 0.46331 | 95.8 | +0.00220 [+0.00037, +0.00441] | +0.0 [+0.0, +0.0] |
| Known marker pair | 0.40203 | 0.72265 | 0.56234 | 100.0 | +0.00096 [-0.00005, +0.00203] | +0.0 [+0.0, +0.0] |
| Same pair, original age | 0.40258 | 0.72019 | 0.56138 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Supervised start | 0.35097 | 0.59695 | 0.47396 | 85.8 | +0.00099 [-0.00320, +0.00516] | +1.0 [+0.0, +2.4] |
| Continued supervision | 0.35206 | 0.60461 | 0.47834 | 81.9 | +0.00092 [-0.00107, +0.00295] | -0.3 [-1.0, +0.0] |
| Mixed start, exact DP mixed | 0.34655 | 0.59414 | 0.47034 | 93.1 | -0.00262 [-0.00735, +0.00140] | +0.0 [+0.0, +0.0] |
| Random, exact DP mixed | 0.39678 | 0.71155 | 0.55417 | 87.5 | +0.00089 [-0.00028, +0.00207] | +0.0 [+0.0, +0.0] |
| Random, exact DP terminal | 0.38471 | 0.68998 | 0.53734 | 85.8 | +0.00168 [+0.00022, +0.00332] | +0.0 [+0.0, +0.0] |
| Supervised start, table 16 | 0.34462 | 0.58937 | 0.46699 | 95.1 | -0.00043 [-0.00441, +0.00281] | +0.3 [+0.0, +1.0] |
| Random start, table 16 | 0.39074 | 0.69706 | 0.54390 | 86.8 | +0.00088 [-0.00009, +0.00193] | +0.0 [+0.0, +0.0] |
| Supervised start, sparse 16 | 0.34700 | 0.58635 | 0.46668 | 96.2 | +0.00144 [-0.00041, +0.00342] | +0.0 [+0.0, +0.0] |
| Random start, sparse 16 | 0.38980 | 0.68678 | 0.53829 | 88.9 | +0.00110 [-0.00000, +0.00229] | +0.0 [+0.0, +0.0] |
| Supervised start, sparse 4 | 0.35493 | 0.58665 | 0.47079 | 94.8 | +0.00179 [-0.00069, +0.00439] | +0.0 [+0.0, +0.0] |
| Random start, sparse 4 (CPU) | 0.37447 | 0.63944 | 0.50695 | 92.0 | +0.00101 [-0.00019, +0.00228] | +0.0 [+0.0, +0.0] |
| Supervised start, sparse 4 (CPU) | 0.35150 | 0.59675 | 0.47413 | 94.4 | -0.00108 [-0.00415, +0.00181] | +0.0 [+0.0, +0.0] |
| Random, imitation terminal | 0.39149 | 0.69591 | 0.54370 | 81.6 | +0.00132 [+0.00024, +0.00247] | +0.0 [+0.0, +0.0] |
| Random, imitation mixed | 0.33885 | 0.55143 | 0.44514 | 100.0 | +0.00184 [+0.00016, +0.00382] | +0.0 [+0.0, +0.0] |
| Terminal start, imitation terminal | 0.34567 | 0.55840 | 0.45203 | 100.0 | +0.00124 [-0.00057, +0.00326] | +0.0 [+0.0, +0.0] |
| Terminal start, imitation mixed | 0.34290 | 0.55379 | 0.44834 | 100.0 | +0.00156 [-0.00056, +0.00384] | +0.0 [+0.0, +0.0] |
| Mixed start, imitation terminal | 0.34172 | 0.55122 | 0.44647 | 100.0 | +0.00124 [-0.00055, +0.00324] | +0.0 [+0.0, +0.0] |
| Mixed start, imitation mixed | 0.34360 | 0.55457 | 0.44909 | 100.0 | +0.00170 [+0.00003, +0.00364] | +0.0 [+0.0, +0.0] |
| PaFu-KV write once | 0.40072 | 0.72361 | 0.56216 | 100.0 | +0.00079 [-0.00024, +0.00186] | +0.0 [+0.0, +0.0] |
| PaFu-KV rescore | 0.40288 | 0.71813 | 0.56050 | 86.1 | +0.00223 [+0.00004, +0.00560] | +0.3 [-1.0, +2.1] |

### Stationary +192

| Policy | +6 | +12 | Mean | Hit % | Mean MSE, stationary minus native | Hit change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Recent only | 0.43398 | 0.79695 | 0.61547 | — | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.45409 | 0.89680 | 0.67544 | 0.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Visual diversity | 0.35412 | 0.58657 | 0.47035 | 95.8 | +0.00924 [+0.00351, +0.01608] | +0.0 [+0.0, +0.0] |
| Known marker pair | 0.40258 | 0.73065 | 0.56662 | 100.0 | +0.00523 [+0.00202, +0.00859] | +0.0 [+0.0, +0.0] |
| Same pair, original age | 0.40258 | 0.72019 | 0.56138 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Supervised start | 0.35406 | 0.60741 | 0.48073 | 85.8 | +0.00776 [+0.00058, +0.01555] | +1.0 [+0.0, +2.4] |
| Continued supervision | 0.35590 | 0.61251 | 0.48421 | 81.6 | +0.00679 [+0.00198, +0.01214] | -0.7 [-1.7, +0.0] |
| Mixed start, exact DP mixed | 0.34768 | 0.59852 | 0.47310 | 93.1 | +0.00013 [-0.00648, +0.00680] | +0.0 [+0.0, +0.0] |
| Random, exact DP mixed | 0.39707 | 0.71613 | 0.55660 | 87.8 | +0.00332 [-0.00185, +0.00807] | +0.3 [+0.0, +1.0] |
| Random, exact DP terminal | 0.38716 | 0.69863 | 0.54290 | 85.8 | +0.00723 [+0.00292, +0.01216] | +0.0 [+0.0, +0.0] |
| Supervised start, table 16 | 0.34699 | 0.59728 | 0.47214 | 95.1 | +0.00472 [-0.00271, +0.01265] | +0.3 [+0.0, +1.0] |
| Random start, table 16 | 0.39121 | 0.70406 | 0.54764 | 86.8 | +0.00462 [+0.00148, +0.00797] | +0.0 [+0.0, +0.0] |
| Supervised start, sparse 16 | 0.34828 | 0.59433 | 0.47130 | 96.2 | +0.00607 [+0.00111, +0.01161] | +0.0 [+0.0, +0.0] |
| Random start, sparse 16 | 0.39064 | 0.69357 | 0.54210 | 88.9 | +0.00491 [+0.00158, +0.00845] | +0.0 [+0.0, +0.0] |
| Supervised start, sparse 4 | 0.35809 | 0.59638 | 0.47723 | 94.8 | +0.00823 [+0.00261, +0.01437] | +0.0 [+0.0, +0.0] |
| Random start, sparse 4 (CPU) | 0.37512 | 0.64731 | 0.51122 | 92.0 | +0.00527 [+0.00157, +0.00928] | +0.0 [+0.0, +0.0] |
| Supervised start, sparse 4 (CPU) | 0.35156 | 0.59830 | 0.47493 | 94.4 | -0.00027 [-0.00822, +0.00731] | +0.0 [+0.0, +0.0] |
| Random, imitation terminal | 0.39297 | 0.70307 | 0.54802 | 81.6 | +0.00564 [+0.00226, +0.00919] | +0.0 [+0.0, +0.0] |
| Random, imitation mixed | 0.34135 | 0.56028 | 0.45081 | 100.0 | +0.00751 [+0.00232, +0.01362] | +0.0 [+0.0, +0.0] |
| Terminal start, imitation terminal | 0.34807 | 0.56703 | 0.45755 | 100.0 | +0.00675 [+0.00161, +0.01261] | +0.0 [+0.0, +0.0] |
| Terminal start, imitation mixed | 0.34505 | 0.56284 | 0.45394 | 100.0 | +0.00716 [+0.00192, +0.01343] | +0.0 [+0.0, +0.0] |
| Mixed start, imitation terminal | 0.34379 | 0.55967 | 0.45173 | 100.0 | +0.00650 [+0.00074, +0.01262] | +0.0 [+0.0, +0.0] |
| Mixed start, imitation mixed | 0.34623 | 0.56365 | 0.45494 | 100.0 | +0.00756 [+0.00242, +0.01345] | +0.0 [+0.0, +0.0] |
| PaFu-KV write once | 0.40135 | 0.73149 | 0.56642 | 100.0 | +0.00504 [+0.00201, +0.00833] | +0.0 [+0.0, +0.0] |
| PaFu-KV rescore | 0.40326 | 0.72607 | 0.56467 | 86.1 | +0.00639 [+0.00255, +0.01082] | +0.3 [-1.0, +2.1] |

All 5,760 native learned-policy pairs matched the archives. The largest absolute terminal mean discrepancy was 9.54e-07.

## Distractors

### Matched-start differences in terminal mean MSE

| First | Second | Native | Stationary +64 | Stationary +192 | Changing +64 | Changing +192 |
|---|---|---:|---:|---:|---:|---:|
| Supervised start, sparse 16 | Mixed start, imitation mixed | +0.01690 [-0.00084, +0.03680] | +0.01387 [-0.00385, +0.03332] | +0.01038 [-0.00745, +0.02900] | +0.01240 [-0.00480, +0.03122] | +0.00891 [-0.00962, +0.02831] |
| Random start, sparse 16 | Random, imitation mixed | +0.00421 [-0.00790, +0.01630] | +0.00346 [-0.00836, +0.01534] | +0.00258 [-0.00913, +0.01427] | -0.00334 [-0.02059, +0.01124] | -0.01228 [-0.02768, +0.00246] |
| Supervised start, sparse 4 | Mixed start, imitation mixed | -0.00022 [-0.01401, +0.01447] | +0.00133 [-0.01288, +0.01626] | -0.00025 [-0.01463, +0.01446] | -0.00265 [-0.01600, +0.01105] | -0.00160 [-0.01625, +0.01322] |
| Random start, sparse 4 (CPU) | Random, imitation mixed | +0.00843 [-0.00694, +0.02456] | +0.00527 [-0.01164, +0.02242] | +0.00406 [-0.01203, +0.02057] | -0.00133 [-0.02191, +0.01870] | -0.00816 [-0.02222, +0.00714] |
| Supervised start, sparse 4 (CPU) | Mixed start, imitation mixed | +0.00085 [-0.01513, +0.01740] | -0.00054 [-0.01566, +0.01513] | -0.00397 [-0.01889, +0.01142] | -0.00092 [-0.01732, +0.01614] | -0.00085 [-0.01671, +0.01574] |
| Random, exact DP mixed | Random, imitation mixed | +0.00812 [-0.00240, +0.01932] | +0.01052 [-0.00069, +0.02185] | +0.00925 [-0.00126, +0.01993] | +0.01348 [-0.00135, +0.02874] | +0.00926 [-0.00917, +0.02888] |
| Mixed start, exact DP mixed | Mixed start, imitation mixed | +0.00339 [-0.01001, +0.01606] | +0.00228 [-0.01127, +0.01492] | +0.00137 [-0.01074, +0.01318] | +0.00147 [-0.00961, +0.01192] | +0.00157 [-0.00966, +0.01238] |

### Native

| Policy | +6 | +12 | Mean | Hit % |
|---|---:|---:|---:|---:|
| Recent only | 0.39341 | 0.72957 | 0.56149 | — |
| FIFO | 0.47082 | 0.81698 | 0.64390 | 0.0 |
| Visual diversity | 0.41243 | 0.70827 | 0.56035 | 55.2 |
| Known marker pair | 0.37103 | 0.64721 | 0.50912 | 100.0 |
| Same pair, original age | 0.37103 | 0.64721 | 0.50912 | 100.0 |
| Supervised start | 0.36173 | 0.61065 | 0.48619 | 78.1 |
| Continued supervision | 0.36533 | 0.61245 | 0.48889 | 75.0 |
| Mixed start, exact DP mixed | 0.35293 | 0.60155 | 0.47724 | 96.9 |
| Random, exact DP mixed | 0.36329 | 0.64285 | 0.50307 | 93.1 |
| Random, exact DP terminal | 0.37269 | 0.63769 | 0.50519 | 93.1 |
| Supervised start, table 16 | 0.35195 | 0.60588 | 0.47891 | 96.2 |
| Random start, table 16 | 0.36481 | 0.63736 | 0.50108 | 92.7 |
| Supervised start, sparse 16 | 0.36346 | 0.61803 | 0.49074 | 97.9 |
| Random start, sparse 16 | 0.36401 | 0.63431 | 0.49916 | 94.1 |
| Supervised start, sparse 4 | 0.34877 | 0.59848 | 0.47363 | 96.5 |
| Random start, sparse 4 (CPU) | 0.36419 | 0.64256 | 0.50338 | 95.8 |
| Supervised start, sparse 4 (CPU) | 0.34789 | 0.60151 | 0.47470 | 98.3 |
| Random, imitation terminal | 0.36441 | 0.63414 | 0.49927 | 94.4 |
| Random, imitation mixed | 0.35919 | 0.63070 | 0.49495 | 93.1 |
| Terminal start, imitation terminal | 0.34576 | 0.58810 | 0.46693 | 98.6 |
| Terminal start, imitation mixed | 0.35178 | 0.59114 | 0.47146 | 97.9 |
| Mixed start, imitation terminal | 0.34522 | 0.59667 | 0.47095 | 97.2 |
| Mixed start, imitation mixed | 0.34885 | 0.59884 | 0.47385 | 99.3 |
| PaFu-KV write once | 0.36109 | 0.64408 | 0.50258 | 100.0 |
| PaFu-KV rescore | 0.36223 | 0.64650 | 0.50436 | 98.3 |

### Stationary +64

| Policy | +6 | +12 | Mean | Hit % | Mean MSE, stationary minus native | Hit change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Recent only | 0.39341 | 0.72957 | 0.56149 | — | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.47082 | 0.81698 | 0.64390 | 0.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Visual diversity | 0.41299 | 0.70803 | 0.56051 | 55.2 | +0.00016 [-0.00116, +0.00158] | +0.0 [+0.0, +0.0] |
| Known marker pair | 0.37169 | 0.64557 | 0.50863 | 100.0 | -0.00049 [-0.00228, +0.00135] | +0.0 [+0.0, +0.0] |
| Same pair, original age | 0.37103 | 0.64721 | 0.50912 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Supervised start | 0.36107 | 0.61057 | 0.48582 | 77.8 | -0.00037 [-0.00466, +0.00416] | -0.3 [-1.7, +1.0] |
| Continued supervision | 0.36690 | 0.61588 | 0.49139 | 74.0 | +0.00250 [-0.00074, +0.00599] | -1.0 [-2.4, +0.3] |
| Mixed start, exact DP mixed | 0.35248 | 0.60139 | 0.47693 | 97.2 | -0.00031 [-0.00341, +0.00296] | +0.3 [+0.0, +1.0] |
| Random, exact DP mixed | 0.36355 | 0.65019 | 0.50687 | 91.7 | +0.00380 [-0.00199, +0.01178] | -1.4 [-3.8, +0.0] |
| Random, exact DP terminal | 0.37171 | 0.63691 | 0.50431 | 93.1 | -0.00088 [-0.00333, +0.00156] | +0.0 [+0.0, +0.0] |
| Supervised start, table 16 | 0.35249 | 0.60608 | 0.47928 | 96.9 | +0.00037 [-0.00230, +0.00308] | +0.7 [+0.0, +1.7] |
| Random start, table 16 | 0.36802 | 0.64248 | 0.50525 | 92.0 | +0.00417 [-0.00058, +0.01045] | -0.7 [-1.7, +0.0] |
| Supervised start, sparse 16 | 0.36325 | 0.61379 | 0.48852 | 97.9 | -0.00223 [-0.00441, -0.00023] | +0.0 [+0.0, +0.0] |
| Random start, sparse 16 | 0.36411 | 0.63551 | 0.49981 | 93.1 | +0.00065 [-0.00187, +0.00391] | -1.0 [-3.1, +0.0] |
| Supervised start, sparse 4 | 0.35043 | 0.60152 | 0.47598 | 96.5 | +0.00235 [-0.00046, +0.00550] | +0.0 [+0.0, +0.0] |
| Random start, sparse 4 (CPU) | 0.36458 | 0.63866 | 0.50162 | 95.5 | -0.00175 [-0.00474, +0.00065] | -0.3 [-1.0, +0.0] |
| Supervised start, sparse 4 (CPU) | 0.34796 | 0.60027 | 0.47411 | 98.6 | -0.00059 [-0.00381, +0.00248] | +0.3 [+0.0, +1.0] |
| Random, imitation terminal | 0.36432 | 0.63201 | 0.49816 | 94.4 | -0.00111 [-0.00319, +0.00085] | +0.0 [+0.0, +0.0] |
| Random, imitation mixed | 0.36063 | 0.63207 | 0.49635 | 91.3 | +0.00140 [-0.00159, +0.00503] | -1.7 [-4.5, +0.0] |
| Terminal start, imitation terminal | 0.34711 | 0.58769 | 0.46740 | 98.6 | +0.00046 [-0.00175, +0.00253] | +0.0 [+0.0, +0.0] |
| Terminal start, imitation mixed | 0.35198 | 0.58945 | 0.47072 | 97.9 | -0.00074 [-0.00365, +0.00209] | +0.0 [+0.0, +0.0] |
| Mixed start, imitation terminal | 0.34510 | 0.59815 | 0.47162 | 97.2 | +0.00068 [-0.00198, +0.00333] | +0.0 [+0.0, +0.0] |
| Mixed start, imitation mixed | 0.35019 | 0.59910 | 0.47465 | 99.3 | +0.00080 [-0.00206, +0.00378] | +0.0 [+0.0, +0.0] |
| PaFu-KV write once | 0.36157 | 0.64162 | 0.50160 | 100.0 | -0.00099 [-0.00290, +0.00098] | +0.0 [+0.0, +0.0] |
| PaFu-KV rescore | 0.36329 | 0.64859 | 0.50594 | 97.6 | +0.00158 [-0.00260, +0.00787] | -0.7 [-1.7, +0.0] |

### Stationary +192

| Policy | +6 | +12 | Mean | Hit % | Mean MSE, stationary minus native | Hit change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Recent only | 0.39341 | 0.72957 | 0.56149 | — | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.47082 | 0.81698 | 0.64390 | 0.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Visual diversity | 0.41460 | 0.70849 | 0.56155 | 55.2 | +0.00119 [-0.00294, +0.00554] | +0.0 [+0.0, +0.0] |
| Known marker pair | 0.37391 | 0.64480 | 0.50935 | 100.0 | +0.00024 [-0.00580, +0.00656] | +0.0 [+0.0, +0.0] |
| Same pair, original age | 0.37103 | 0.64721 | 0.50912 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Supervised start | 0.36191 | 0.60919 | 0.48555 | 78.1 | -0.00064 [-0.00754, +0.00632] | +0.0 [-1.7, +1.7] |
| Continued supervision | 0.37064 | 0.61794 | 0.49429 | 74.3 | +0.00540 [-0.00153, +0.01348] | -0.7 [-2.1, +0.7] |
| Mixed start, exact DP mixed | 0.35513 | 0.60503 | 0.48008 | 97.2 | +0.00284 [-0.00424, +0.01016] | +0.3 [+0.0, +1.0] |
| Random, exact DP mixed | 0.36487 | 0.64909 | 0.50698 | 91.7 | +0.00392 [-0.00443, +0.01386] | -1.4 [-3.8, +0.0] |
| Random, exact DP terminal | 0.37365 | 0.63784 | 0.50575 | 93.1 | +0.00056 [-0.00556, +0.00700] | +0.0 [+0.0, +0.0] |
| Supervised start, table 16 | 0.35425 | 0.60715 | 0.48070 | 96.9 | +0.00179 [-0.00468, +0.00815] | +0.7 [+0.0, +1.7] |
| Random start, table 16 | 0.37143 | 0.64209 | 0.50676 | 92.0 | +0.00567 [-0.00148, +0.01382] | -0.7 [-1.7, +0.0] |
| Supervised start, sparse 16 | 0.36425 | 0.61394 | 0.48909 | 97.9 | -0.00165 [-0.00730, +0.00378] | +0.0 [+0.0, +0.0] |
| Random start, sparse 16 | 0.36575 | 0.63488 | 0.50032 | 93.1 | +0.00116 [-0.00454, +0.00702] | -1.0 [-3.1, +0.0] |
| Supervised start, sparse 4 | 0.35377 | 0.60316 | 0.47846 | 96.5 | +0.00484 [-0.00144, +0.01145] | +0.0 [+0.0, +0.0] |
| Random start, sparse 4 (CPU) | 0.36660 | 0.63699 | 0.50179 | 95.5 | -0.00158 [-0.00681, +0.00379] | -0.3 [-1.0, +0.0] |
| Supervised start, sparse 4 (CPU) | 0.34883 | 0.60066 | 0.47474 | 98.6 | +0.00004 [-0.00687, +0.00688] | +0.3 [+0.0, +1.0] |
| Random, imitation terminal | 0.36592 | 0.63177 | 0.49885 | 94.4 | -0.00043 [-0.00618, +0.00527] | +0.0 [+0.0, +0.0] |
| Random, imitation mixed | 0.36315 | 0.63232 | 0.49774 | 91.3 | +0.00279 [-0.00343, +0.00944] | -1.7 [-4.5, +0.0] |
| Terminal start, imitation terminal | 0.34993 | 0.58993 | 0.46993 | 98.6 | +0.00300 [-0.00297, +0.00895] | +0.0 [+0.0, +0.0] |
| Terminal start, imitation mixed | 0.35403 | 0.59178 | 0.47290 | 98.3 | +0.00144 [-0.00576, +0.00885] | +0.3 [+0.0, +1.0] |
| Mixed start, imitation terminal | 0.34739 | 0.60037 | 0.47388 | 97.2 | +0.00293 [-0.00393, +0.00983] | +0.0 [+0.0, +0.0] |
| Mixed start, imitation mixed | 0.35435 | 0.60308 | 0.47871 | 99.3 | +0.00487 [-0.00253, +0.01253] | +0.0 [+0.0, +0.0] |
| PaFu-KV write once | 0.36351 | 0.63885 | 0.50118 | 100.0 | -0.00140 [-0.00736, +0.00485] | +0.0 [+0.0, +0.0] |
| PaFu-KV rescore | 0.36467 | 0.64498 | 0.50483 | 97.6 | +0.00046 [-0.00713, +0.00903] | -0.7 [-1.7, +0.0] |

### Changing +64

| Policy | +6 | +12 | Mean | Hit % | Mean MSE, changing minus stationary | Hit change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Recent only | 0.39341 | 0.72957 | 0.56149 | — | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.47082 | 0.81698 | 0.64390 | 0.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Visual diversity | 0.42283 | 0.75460 | 0.58872 | 44.8 | +0.02821 [+0.00983, +0.04929] | -10.4 [-18.7, -4.2] |
| Known marker pair | 0.37169 | 0.64557 | 0.50863 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Same pair, original age | 0.37103 | 0.64721 | 0.50912 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Supervised start | 0.36100 | 0.61562 | 0.48831 | 76.7 | +0.00249 [-0.00230, +0.00824] | -1.0 [-2.8, +0.7] |
| Continued supervision | 0.36784 | 0.61513 | 0.49149 | 72.6 | +0.00010 [-0.00499, +0.00487] | -1.4 [-3.5, +0.3] |
| Mixed start, exact DP mixed | 0.35110 | 0.60226 | 0.47668 | 95.8 | -0.00025 [-0.00543, +0.00387] | -1.4 [-3.1, +0.0] |
| Random, exact DP mixed | 0.37178 | 0.65789 | 0.51484 | 86.5 | +0.00797 [-0.00207, +0.01788] | -5.2 [-10.1, -0.7] |
| Random, exact DP terminal | 0.37677 | 0.65186 | 0.51431 | 87.8 | +0.01000 [-0.00394, +0.02618] | -5.2 [-9.0, -2.1] |
| Supervised start, table 16 | 0.35163 | 0.60496 | 0.47829 | 95.8 | -0.00099 [-0.00440, +0.00222] | -1.0 [-2.4, +0.0] |
| Random start, table 16 | 0.36708 | 0.64012 | 0.50360 | 89.6 | -0.00166 [-0.00597, +0.00267] | -2.4 [-4.5, -0.7] |
| Supervised start, sparse 16 | 0.36195 | 0.61328 | 0.48762 | 97.6 | -0.00090 [-0.00466, +0.00254] | -0.3 [-1.0, +0.0] |
| Random start, sparse 16 | 0.36744 | 0.62859 | 0.49802 | 93.8 | -0.00179 [-0.00765, +0.00265] | +0.7 [+0.0, +2.1] |
| Supervised start, sparse 4 | 0.34978 | 0.59535 | 0.47256 | 95.5 | -0.00341 [-0.00729, +0.00063] | -1.0 [-2.8, +0.0] |
| Random start, sparse 4 (CPU) | 0.36462 | 0.63544 | 0.50003 | 92.7 | -0.00160 [-0.00845, +0.00558] | -2.8 [-4.9, -1.0] |
| Supervised start, sparse 4 (CPU) | 0.34879 | 0.59979 | 0.47429 | 97.6 | +0.00018 [-0.00333, +0.00400] | -1.0 [-2.4, +0.0] |
| Random, imitation terminal | 0.36768 | 0.63431 | 0.50100 | 89.6 | +0.00283 [-0.00512, +0.01132] | -4.9 [-8.0, -2.1] |
| Random, imitation mixed | 0.36343 | 0.63928 | 0.50136 | 88.5 | +0.00500 [-0.00338, +0.01506] | -2.8 [-5.9, +0.0] |
| Terminal start, imitation terminal | 0.34876 | 0.58874 | 0.46875 | 98.3 | +0.00135 [-0.00217, +0.00504] | -0.3 [-1.0, +0.0] |
| Terminal start, imitation mixed | 0.35316 | 0.59108 | 0.47212 | 97.2 | +0.00140 [-0.00226, +0.00442] | -0.7 [-1.7, +0.0] |
| Mixed start, imitation terminal | 0.34330 | 0.59757 | 0.47043 | 97.2 | -0.00119 [-0.00420, +0.00178] | +0.0 [-1.0, +1.0] |
| Mixed start, imitation mixed | 0.35122 | 0.59921 | 0.47521 | 99.0 | +0.00057 [-0.00236, +0.00326] | -0.3 [-1.0, +0.0] |
| PaFu-KV write once | 0.36190 | 0.63999 | 0.50095 | 100.0 | -0.00065 [-0.00236, +0.00078] | +0.0 [+0.0, +0.0] |
| PaFu-KV rescore | 0.36341 | 0.64745 | 0.50543 | 97.2 | -0.00051 [-0.00207, +0.00077] | -0.3 [-1.0, +0.0] |

### Changing +192

| Policy | +6 | +12 | Mean | Hit % | Mean MSE, changing minus stationary | Hit change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Recent only | 0.39341 | 0.72957 | 0.56149 | — | +0.00000 [+0.00000, +0.00000] | — |
| FIFO | 0.47082 | 0.81698 | 0.64390 | 0.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Visual diversity | 0.43104 | 0.75340 | 0.59222 | 40.6 | +0.03068 [+0.01369, +0.05010] | -14.6 [-22.9, -7.3] |
| Known marker pair | 0.37391 | 0.64480 | 0.50935 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Same pair, original age | 0.37103 | 0.64721 | 0.50912 | 100.0 | +0.00000 [+0.00000, +0.00000] | +0.0 [+0.0, +0.0] |
| Supervised start | 0.36406 | 0.61539 | 0.48973 | 74.7 | +0.00418 [-0.00172, +0.01194] | -3.5 [-5.2, -1.7] |
| Continued supervision | 0.36596 | 0.62432 | 0.49514 | 71.5 | +0.00085 [-0.00769, +0.00875] | -2.8 [-5.2, -0.7] |
| Mixed start, exact DP mixed | 0.35401 | 0.60686 | 0.48044 | 95.5 | +0.00035 [-0.00532, +0.00576] | -1.7 [-3.8, +0.0] |
| Random, exact DP mixed | 0.38030 | 0.66671 | 0.52351 | 79.5 | +0.01652 [+0.00430, +0.02901] | -12.2 [-18.1, -6.6] |
| Random, exact DP terminal | 0.39297 | 0.66069 | 0.52683 | 83.7 | +0.02108 [+0.00560, +0.03993] | -9.4 [-13.9, -5.2] |
| Supervised start, table 16 | 0.35313 | 0.60521 | 0.47917 | 95.8 | -0.00153 [-0.00530, +0.00251] | -1.0 [-2.4, +0.0] |
| Random start, table 16 | 0.37062 | 0.63788 | 0.50425 | 87.2 | -0.00250 [-0.00835, +0.00322] | -4.9 [-6.9, -2.8] |
| Supervised start, sparse 16 | 0.36267 | 0.61287 | 0.48777 | 97.2 | -0.00132 [-0.00629, +0.00309] | -0.7 [-1.7, +0.0] |
| Random start, sparse 16 | 0.37205 | 0.63189 | 0.50197 | 93.1 | +0.00165 [-0.00353, +0.00795] | +0.0 [-1.4, +1.7] |
| Supervised start, sparse 4 | 0.35536 | 0.59916 | 0.47726 | 95.5 | -0.00120 [-0.00569, +0.00388] | -1.0 [-2.8, +0.0] |
| Random start, sparse 4 (CPU) | 0.37048 | 0.64169 | 0.50609 | 89.9 | +0.00429 [-0.00655, +0.01668] | -5.6 [-9.4, -2.4] |
| Supervised start, sparse 4 (CPU) | 0.35234 | 0.60368 | 0.47801 | 97.2 | +0.00327 [+0.00018, +0.00656] | -1.4 [-2.8, -0.3] |
| Random, imitation terminal | 0.38268 | 0.65301 | 0.51784 | 80.6 | +0.01900 [+0.00464, +0.03477] | -13.9 [-18.4, -9.4] |
| Random, imitation mixed | 0.37249 | 0.65601 | 0.51425 | 80.6 | +0.01651 [+0.00553, +0.02851] | -10.8 [-14.9, -6.9] |
| Terminal start, imitation terminal | 0.35398 | 0.59026 | 0.47212 | 97.2 | +0.00219 [-0.00431, +0.00891] | -1.4 [-2.8, -0.3] |
| Terminal start, imitation mixed | 0.35337 | 0.59234 | 0.47286 | 96.2 | -0.00004 [-0.00521, +0.00474] | -2.1 [-4.5, -0.3] |
| Mixed start, imitation terminal | 0.34682 | 0.60199 | 0.47440 | 95.1 | +0.00053 [-0.00443, +0.00529] | -2.1 [-3.8, -0.7] |
| Mixed start, imitation mixed | 0.35462 | 0.60310 | 0.47886 | 98.3 | +0.00015 [-0.00364, +0.00424] | -1.0 [-2.4, +0.0] |
| PaFu-KV write once | 0.36644 | 0.63940 | 0.50292 | 99.7 | +0.00174 [-0.00250, +0.00793] | -0.3 [-1.0, +0.0] |
| PaFu-KV rescore | 0.36688 | 0.64463 | 0.50575 | 96.9 | +0.00093 [-0.00279, +0.00629] | -0.7 [-2.1, +0.0] |

All 5,760 native learned-policy pairs matched the archives. The largest absolute terminal mean discrepancy was 7.75e-07.

Each cell uses 32 development families, three siblings and three trained pairs. Intervals use 20,000 paired whole-family draws at seed 65433, conditional on these fits with no multiplicity correction. The JSON contains all terminal horizons, pairs, hits, seed means and family contrasts against each sparse arm. Recent only has no historical slots. Both known-marker controls are privileged. No model was refit. The test concerns prediction under a delay shift and does not establish physical success or confirmation-set generalization.
