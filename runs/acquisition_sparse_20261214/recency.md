# Reserving the latest eligible frame in PushT

An exploratory deployment change to two frozen PaFu-KV adaptations, prompted by [slot replacements](slots_paired.md). Each modified policy always keeps the frame just outside the four-frame window. Salience chooses between the two prior residents. Every decision is irreversible. Neither policy sees marker labels, episode identity, actions or future frames. The original and modified policies share the same weights. No model was refit.

All rows use the same frozen A6 reader with two historical slots. The endpoint is the mean standardized forecast MSE at +6 and +12 after the last decision. The rate columns count how many of the two stored frames show the marker. Scores cover every episode, including those that never retained a marker. See the [design](recency_plan.md).

## Changing +192

| Policy | +6 | +12 | Mean MSE | Zero | One | Two |
|---|---:|---:|---:|---:|---:|---:|
| Write once + latest | 0.37034 | 0.63456 | 0.50245 | 1.4% | 98.6% | 0.0% |
| PaFu-KV write once | 0.36644 | 0.63940 | 0.50292 | 0.3% | 9.0% | 90.6% |
| Rescore + latest | 0.36948 | 0.64074 | 0.50511 | 6.2% | 93.8% | 0.0% |
| PaFu-KV rescore | 0.36688 | 0.64463 | 0.50575 | 3.1% | 18.7% | 78.1% |
| Supervised start, sparse 4 (CPU) | 0.35234 | 0.60368 | 0.47801 | 2.8% | 92.4% | 4.9% |
| Random start, sparse 4 (CPU) | 0.37048 | 0.64169 | 0.50609 | 10.1% | 35.1% | 54.9% |
| Supervised start, full-prefix imitation | 0.35462 | 0.60310 | 0.47886 | 1.7% | 98.3% | 0.0% |
| Random start, full-prefix imitation | 0.37249 | 0.65601 | 0.51425 | 19.4% | 45.1% | 35.4% |
| Supervised start, sparse 16 | 0.36267 | 0.61287 | 0.48777 | 2.8% | 95.1% | 2.1% |

Negative differences favor the modified policy. Each bracket gives a paired 95% interval.

| Modified policy | Comparator | Mean MSE difference | +6 | +12 |
|---|---|---:|---:|---:|
| Write once + latest | PaFu-KV write once | -0.00047 [-0.01715, +0.01642] | +0.00391 [-0.00843, +0.01667] | -0.00484 [-0.02867, +0.01902] |
| Write once + latest | Supervised start, sparse 4 (CPU) | +0.02444 [+0.00407, +0.04619] | +0.01800 [+0.00275, +0.03599] | +0.03088 [+0.00246, +0.05997] |
| Write once + latest | Random start, sparse 4 (CPU) | -0.00364 [-0.01991, +0.01369] | -0.00014 [-0.01025, +0.01032] | -0.00714 [-0.03299, +0.02129] |
| Write once + latest | Supervised start, full-prefix imitation | +0.02359 [+0.00418, +0.04723] | +0.01572 [+0.00127, +0.03453] | +0.03145 [+0.00420, +0.06141] |
| Write once + latest | Random start, full-prefix imitation | -0.01180 [-0.03260, +0.00911] | -0.00214 [-0.01585, +0.01191] | -0.02145 [-0.05324, +0.00940] |
| Write once + latest | Supervised start, sparse 16 | +0.01468 [-0.00447, +0.03537] | +0.00768 [-0.00921, +0.02662] | +0.02169 [-0.00621, +0.05037] |
| Rescore + latest | PaFu-KV rescore | -0.00064 [-0.01570, +0.01461] | +0.00260 [-0.00977, +0.01498] | -0.00389 [-0.02572, +0.01800] |
| Rescore + latest | Supervised start, sparse 4 (CPU) | +0.02710 [+0.00746, +0.04823] | +0.01713 [+0.00163, +0.03465] | +0.03707 [+0.00881, +0.06616] |
| Rescore + latest | Random start, sparse 4 (CPU) | -0.00098 [-0.02074, +0.01845] | -0.00100 [-0.01340, +0.01117] | -0.00095 [-0.03098, +0.02995] |
| Rescore + latest | Supervised start, full-prefix imitation | +0.02625 [+0.00513, +0.05018] | +0.01486 [-0.00043, +0.03428] | +0.03764 [+0.00737, +0.06884] |
| Rescore + latest | Random start, full-prefix imitation | -0.00914 [-0.03338, +0.01383] | -0.00301 [-0.01958, +0.01262] | -0.01527 [-0.05055, +0.01780] |
| Rescore + latest | Supervised start, sparse 16 | +0.01734 [-0.00079, +0.03644] | +0.00681 [-0.00923, +0.02426] | +0.02787 [+0.00049, +0.05654] |

Change in percentage points relative to the corresponding original policy

| Modified policy | Zero | One | Two |
|---|---:|---:|---:|
| Write once + latest | +1.0 [+0.0, +2.8] | +89.6 [+83.3, +94.8] | -90.6 [-95.5, -84.7] |
| Rescore + latest | +3.1 [+1.4, +4.9] | +75.0 [+66.7, +82.6] | -78.1 [-85.1, -70.5] |

## Native

| Policy | +6 | +12 | Mean MSE | Zero | One | Two |
|---|---:|---:|---:|---:|---:|---:|
| Write once + latest | 0.36521 | 0.63314 | 0.49917 | 0.7% | 99.3% | 0.0% |
| PaFu-KV write once | 0.36109 | 0.64408 | 0.50258 | 0.0% | 4.5% | 95.5% |
| Rescore + latest | 0.36216 | 0.63267 | 0.49742 | 3.5% | 96.5% | 0.0% |
| PaFu-KV rescore | 0.36223 | 0.64650 | 0.50436 | 1.7% | 14.9% | 83.3% |
| Supervised start, sparse 4 (CPU) | 0.34789 | 0.60151 | 0.47470 | 1.7% | 88.5% | 9.7% |
| Random start, sparse 4 (CPU) | 0.36419 | 0.64256 | 0.50338 | 4.2% | 27.8% | 68.1% |
| Supervised start, full-prefix imitation | 0.34885 | 0.59884 | 0.47385 | 0.7% | 99.3% | 0.0% |
| Random start, full-prefix imitation | 0.35919 | 0.63070 | 0.49495 | 6.9% | 36.1% | 56.9% |
| Supervised start, sparse 16 | 0.36346 | 0.61803 | 0.49074 | 2.1% | 94.1% | 3.8% |

Negative differences favor the modified policy. Each bracket gives a paired 95% interval.

| Modified policy | Comparator | Mean MSE difference | +6 | +12 |
|---|---|---:|---:|---:|
| Write once + latest | PaFu-KV write once | -0.00341 [-0.01995, +0.01472] | +0.00411 [-0.00686, +0.01617] | -0.01094 [-0.03551, +0.01544] |
| Write once + latest | Supervised start, sparse 4 (CPU) | +0.02447 [+0.00395, +0.04653] | +0.01732 [+0.00261, +0.03370] | +0.03162 [+0.00251, +0.06258] |
| Write once + latest | Random start, sparse 4 (CPU) | -0.00420 [-0.02332, +0.01480] | +0.00101 [-0.01254, +0.01339] | -0.00942 [-0.03691, +0.01999] |
| Write once + latest | Supervised start, full-prefix imitation | +0.02532 [+0.00370, +0.05133] | +0.01636 [+0.00028, +0.03673] | +0.03429 [+0.00359, +0.06816] |
| Write once + latest | Random start, full-prefix imitation | +0.00422 [-0.01297, +0.02270] | +0.00601 [-0.00588, +0.01842] | +0.00243 [-0.02192, +0.02912] |
| Write once + latest | Supervised start, sparse 16 | +0.00843 [-0.01274, +0.03044] | +0.00175 [-0.01508, +0.01861] | +0.01511 [-0.01781, +0.04955] |
| Rescore + latest | PaFu-KV rescore | -0.00695 [-0.02257, +0.00987] | -0.00007 [-0.01029, +0.01147] | -0.01382 [-0.03778, +0.01156] |
| Rescore + latest | Supervised start, sparse 4 (CPU) | +0.02272 [+0.00179, +0.04527] | +0.01427 [-0.00088, +0.03083] | +0.03116 [+0.00138, +0.06325] |
| Rescore + latest | Random start, sparse 4 (CPU) | -0.00596 [-0.02764, +0.01500] | -0.00203 [-0.01564, +0.01072] | -0.00989 [-0.04165, +0.02269] |
| Rescore + latest | Supervised start, full-prefix imitation | +0.02357 [-0.00044, +0.05109] | +0.01331 [-0.00372, +0.03454] | +0.03383 [-0.00018, +0.06975] |
| Rescore + latest | Random start, full-prefix imitation | +0.00247 [-0.01766, +0.02255] | +0.00297 [-0.01005, +0.01577] | +0.00197 [-0.02657, +0.03123] |
| Rescore + latest | Supervised start, sparse 16 | +0.00667 [-0.01403, +0.02816] | -0.00130 [-0.01720, +0.01453] | +0.01464 [-0.01784, +0.04940] |

Change in percentage points relative to the corresponding original policy

| Modified policy | Zero | One | Two |
|---|---:|---:|---:|
| Write once + latest | +0.7 [+0.0, +1.7] | +94.8 [+91.3, +97.9] | -95.5 [-97.9, -92.4] |
| Rescore + latest | +1.7 [+0.3, +3.5] | +81.6 [+75.3, +87.5] | -83.3 [-88.5, -77.8] |

## Stationary +192

| Policy | +6 | +12 | Mean MSE | Zero | One | Two |
|---|---:|---:|---:|---:|---:|---:|
| Write once + latest | 0.36983 | 0.63384 | 0.50183 | 0.3% | 99.7% | 0.0% |
| PaFu-KV write once | 0.36351 | 0.63885 | 0.50118 | 0.0% | 4.2% | 95.8% |
| Rescore + latest | 0.36677 | 0.63606 | 0.50141 | 3.8% | 96.2% | 0.0% |
| PaFu-KV rescore | 0.36467 | 0.64498 | 0.50483 | 2.4% | 14.2% | 83.3% |
| Supervised start, sparse 4 (CPU) | 0.34883 | 0.60066 | 0.47474 | 1.4% | 88.9% | 9.7% |
| Random start, sparse 4 (CPU) | 0.36660 | 0.63699 | 0.50179 | 4.5% | 27.8% | 67.7% |
| Supervised start, full-prefix imitation | 0.35435 | 0.60308 | 0.47871 | 0.7% | 99.3% | 0.0% |
| Random start, full-prefix imitation | 0.36315 | 0.63232 | 0.49774 | 8.7% | 36.5% | 54.9% |
| Supervised start, sparse 16 | 0.36425 | 0.61394 | 0.48909 | 2.1% | 94.1% | 3.8% |

Negative differences favor the modified policy. Each bracket gives a paired 95% interval.

| Modified policy | Comparator | Mean MSE difference | +6 | +12 |
|---|---|---:|---:|---:|
| Write once + latest | PaFu-KV write once | +0.00065 [-0.01509, +0.01719] | +0.00632 [-0.00436, +0.01785] | -0.00501 [-0.02799, +0.01861] |
| Write once + latest | Supervised start, sparse 4 (CPU) | +0.02709 [+0.00631, +0.04936] | +0.02100 [+0.00513, +0.03956] | +0.03318 [+0.00506, +0.06268] |
| Write once + latest | Random start, sparse 4 (CPU) | +0.00004 [-0.01881, +0.01809] | +0.00324 [-0.01010, +0.01555] | -0.00315 [-0.02956, +0.02396] |
| Write once + latest | Supervised start, full-prefix imitation | +0.02312 [+0.00259, +0.04685] | +0.01549 [-0.00014, +0.03440] | +0.03075 [+0.00206, +0.06142] |
| Write once + latest | Random start, full-prefix imitation | +0.00410 [-0.01178, +0.02109] | +0.00668 [-0.00438, +0.01822] | +0.00152 [-0.02114, +0.02548] |
| Write once + latest | Supervised start, sparse 16 | +0.01274 [-0.00765, +0.03435] | +0.00559 [-0.01284, +0.02514] | +0.01990 [-0.00936, +0.04989] |
| Rescore + latest | PaFu-KV rescore | -0.00341 [-0.01834, +0.01209] | +0.00209 [-0.00803, +0.01332] | -0.00892 [-0.03184, +0.01446] |
| Rescore + latest | Supervised start, sparse 4 (CPU) | +0.02667 [+0.00655, +0.04869] | +0.01794 [+0.00202, +0.03623] | +0.03541 [+0.00734, +0.06466] |
| Rescore + latest | Random start, sparse 4 (CPU) | -0.00038 [-0.02018, +0.01806] | +0.00017 [-0.01296, +0.01255] | -0.00093 [-0.02953, +0.02710] |
| Rescore + latest | Supervised start, full-prefix imitation | +0.02270 [+0.00051, +0.04690] | +0.01242 [-0.00345, +0.03184] | +0.03298 [+0.00165, +0.06507] |
| Rescore + latest | Random start, full-prefix imitation | +0.00368 [-0.01262, +0.02050] | +0.00361 [-0.00833, +0.01512] | +0.00374 [-0.01932, +0.02795] |
| Rescore + latest | Supervised start, sparse 16 | +0.01232 [-0.00681, +0.03226] | +0.00252 [-0.01493, +0.02073] | +0.02213 [-0.00585, +0.05119] |

Change in percentage points relative to the corresponding original policy

| Modified policy | Zero | One | Two |
|---|---:|---:|---:|
| Write once + latest | +0.3 [+0.0, +1.0] | +95.5 [+92.0, +98.3] | -95.8 [-98.3, -92.7] |
| Rescore + latest | +1.4 [+0.3, +2.8] | +81.9 [+76.0, +87.5] | -83.3 [-88.5, -77.8] |

## Deployment checks

Every original PaFu terminal pair matched its archive. All forecasts used the carried observations, incoming actions and ages for the two PaFu slots. Each modified update retained the arrival and either the previous winner or the previous arrival. We checked every transition. The second slot is never filled by looking up a discarded observation.

| Condition | Write-once calls | Rescore calls | Rescore rows |
|---|---:|---:|---:|
| Changing +192 | 23,196 | 23,004 | 69,012 |
| Native | 4,764 | 4,572 | 13,716 |
| Stationary +192 | 23,196 | 23,004 | 69,012 |

Work is per fitted policy across all 96 histories, identical to each original variant. Write-once evaluates one row per arrival and keeps two extra float32 scores (8 bytes). Rescoring evaluates all three candidates at every overflow, including the reserved one, with no persistent scores. These counts exclude the common world model and offline audits. The comparison matches the frame budget. Sparse and imitation policies have different inputs, training procedures and computation.

We average three v5c siblings and three fitted seeds within each of the 32 development families. Intervals use 20,000 paired family bootstrap draws with seed 65433, conditional on these fits and without multiplicity adjustment. These reused histories measure forecast quality. Generalization to new families and physical task success remain open.
