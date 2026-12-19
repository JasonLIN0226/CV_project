# Annotation-free PushT development results

Scores average +6 and +12 observation-space I-JEPA feature MSE across 96 episodes and three reader–selector pairs. The table uses the original standardized 5,120 coordinates. Lower is better. The control query occurs 20 frames earlier. Both variants reuse development families. [Design and hypotheses](protocol.md) · [Intervals, separate horizons, seed means and raw errors](summary.json)

| Arm | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| A0 | 0.615466 | 0.561488 | 0.769168 | 0.749243 |
| A-empty | 0.615512 | 0.563393 | 0.793791 | 0.761606 |
| A1 | 0.614072 | 0.620493 | 0.747937 | 0.757834 |
| A2 | 0.614131 | 0.561472 | 0.792569 | 0.760599 |
| A3 | 0.614199 | 0.561528 | 0.792610 | 0.760588 |
| first | 0.614173 | 0.561398 | 0.792545 | 0.760651 |
| spread | 0.614190 | 0.561471 | 0.792644 | 0.760515 |
| diversity | 0.614074 | 0.561528 | 0.792400 | 0.760559 |
| A4 | 0.614103 | 0.561563 | 0.792555 | 0.760539 |
| A4_stochastic | 0.614101 | 0.561525 | 0.792533 | 0.760582 |
| A6 | 0.430916 | 0.460994 | 1.025327 | 0.919532 |
| masked | 0.613978 | 0.561508 | 0.791066 | 0.760177 |
| A2_swap | 0.614336 | 0.561725 | 0.791365 | 0.760266 |
| A3_swap | 0.614301 | 0.561662 | 0.791331 | 0.760438 |
| A4_swap | 0.614215 | 0.561655 | 0.791388 | 0.760268 |
| A6_masked | 0.654614 | 0.617372 | 0.833295 | 0.798639 |
| A6_swap | 0.847133 | 0.763861 | 0.971150 | 0.918501 |

## Paired differences

Each row subtracts the second method from the first. Negative differences favor the first method. Intervals use 20,000 paired family bootstrap draws conditional on the three fixed seed pairs. They are exploratory and unadjusted for multiple contrasts.

| Contrast | Clean terminal MSE [95% interval] | Distractor terminal MSE [95% interval] |
|---|---:|---:|
| A-empty minus A0 | +0.000046 [-0.002825, +0.002767] | +0.001905 [-0.000776, +0.004617] |
| A1 minus A0 | -0.001394 [-0.005944, +0.002631] | +0.059005 [+0.040260, +0.078840] |
| A2 minus A0 | -0.001335 [-0.003975, +0.001240] | -0.000017 [-0.003021, +0.002728] |
| A2 minus A-empty | -0.001381 [-0.002766, +0.000011] | -0.001921 [-0.003387, -0.000489] |
| A2 minus masked | +0.000153 [-0.000158, +0.000450] | -0.000037 [-0.000245, +0.000177] |
| A2 minus A2_swap | -0.000205 [-0.000623, +0.000211] | -0.000254 [-0.000585, +0.000085] |
| A3 minus A0 | -0.001267 [-0.003900, +0.001330] | +0.000040 [-0.002984, +0.002789] |
| A3 minus A-empty | -0.001313 [-0.002709, +0.000094] | -0.001865 [-0.003410, -0.000362] |
| A3 minus masked | +0.000221 [-0.000088, +0.000530] | +0.000020 [-0.000266, +0.000297] |
| A3 minus A3_swap | -0.000101 [-0.000554, +0.000352] | -0.000134 [-0.000541, +0.000270] |
| A4 minus A0 | -0.001363 [-0.004016, +0.001209] | +0.000075 [-0.002931, +0.002849] |
| A4 minus A-empty | -0.001410 [-0.002775, -0.000030] | -0.001830 [-0.003331, -0.000355] |
| A4 minus masked | +0.000125 [-0.000153, +0.000406] | +0.000055 [-0.000211, +0.000321] |
| A4 minus A4_swap | -0.000113 [-0.000595, +0.000372] | -0.000092 [-0.000515, +0.000351] |
| A6 minus A0 | -0.184550 [-0.229496, -0.135281] | -0.100494 [-0.142042, -0.060250] |
| A6 minus A-empty | -0.184596 [-0.228875, -0.135742] | -0.102399 [-0.143002, -0.062619] |
| A6 minus A6_masked | -0.223699 [-0.275171, -0.169324] | -0.156378 [-0.200813, -0.113290] |
| A6 minus A6_swap | -0.416217 [-0.505672, -0.328929] | -0.302868 [-0.386029, -0.224531] |
| A4 minus A2 | -0.000028 [-0.000187, +0.000132] | +0.000091 [-0.000015, +0.000208] |
| A4 minus A3 | -0.000097 [-0.000298, +0.000108] | +0.000035 [-0.000117, +0.000193] |
| A4 minus first | -0.000070 [-0.000286, +0.000149] | +0.000165 [-0.000003, +0.000336] |
| A4 minus spread | -0.000088 [-0.000289, +0.000119] | +0.000092 [-0.000054, +0.000249] |
| A4 minus diversity | +0.000029 [-0.000112, +0.000185] | +0.000035 [-0.000140, +0.000220] |
| A4 minus A4_stochastic | +0.000002 [-0.000058, +0.000062] | +0.000038 [-0.000075, +0.000165] |
| A4 minus A6 | +0.183187 [+0.134211, +0.227624] | +0.100569 [+0.060982, +0.140832] |

## v5b costs and checks

Jobs 26368484, 26369536, 26370185. Devices NVIDIA RTX PRO 6000 Blackwell Server Edition, NVIDIA RTX PRO 6000 Blackwell Server Edition, NVIDIA RTX PRO 6000 Blackwell Server Edition. Two history slots use 1056 bytes, and full history uses at most 27984 bytes, excluding the shared recent window and weights. No simulator interactions. Largest absolute mismatch between pair-table and reconstructed MSE was 1.43e-06. The maximum within-family control target differences at the two horizons were [0.0, 0.0].

| Stage | Trainable parameters | Updates | Predictions | Median seconds |
|---|---:|---:|---:|---:|
| A0 | 336,896 | 2,700 | 172,800 | 13.16 |
| empty | 567,552 | 2,700 | 175,680 | 6.86 |
| diverse | 567,552 | 2,700 | 175,680 | 7.38 |
| full | 567,552 | 2,700 | 175,680 | 6.36 |
| costs | 0 | 0 | 3,544,272 | 0.26 |
| A4 | 329,985 | 1,350 | 0 | 89.80 |

Median synchronized milliseconds per padded batch of 96 development episodes, excluding feature extraction and final coefficient decoding. A4 uses the A3 readout after running its selector over the complete stream. Selection and prediction times are separate.

| Stage | Milliseconds |
|---|---:|
| A0 | 0.084 |
| A-empty | 0.452 |
| A3 | 0.441 |
| A6 | 0.445 |
| A4_select | 18.574 |
| diversity_select | 5.705 |

## v5c costs and checks

Jobs 26368792, 26369711, 26368395. Devices NVIDIA L40S, NVIDIA L40S, NVIDIA RTX PRO 6000 Blackwell Server Edition. Two history slots use 1056 bytes, and full history uses at most 27984 bytes, excluding the shared recent window and weights. No simulator interactions. Largest absolute mismatch between pair-table and reconstructed MSE was 1.73e-06. The maximum within-family control target differences at the two horizons were [0.0, 0.0].

| Stage | Trainable parameters | Updates | Predictions | Median seconds |
|---|---:|---:|---:|---:|
| A0 | 336,896 | 2,700 | 172,800 | 12.03 |
| empty | 567,552 | 2,700 | 175,680 | 6.87 |
| diverse | 567,552 | 2,700 | 175,680 | 7.33 |
| full | 567,552 | 2,700 | 175,680 | 6.31 |
| costs | 0 | 0 | 3,544,272 | 0.28 |
| A4 | 329,985 | 1,350 | 0 | 155.64 |

Median synchronized milliseconds per padded batch of 96 development episodes, excluding feature extraction and final coefficient decoding. A4 uses the A3 readout after running its selector over the complete stream. Selection and prediction times are separate.

| Stage | Milliseconds |
|---|---:|
| A0 | 0.077 |
| A-empty | 0.436 |
| A3 | 0.427 |
| A6 | 0.450 |
| A4_select | 18.598 |
| diversity_select | 5.700 |
