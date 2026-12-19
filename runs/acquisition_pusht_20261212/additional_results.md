# Cross-attention and joint training on PushT

[Development design](additional_arms.md) · [Seed estimates, horizon means, raw error and all contrasts](additional_summary.json)

Standardized +6 and +12 full-coordinate MSE on 32 development families per variant, averaged over siblings and three prespecified reader–selector seed pairs. All arms deploy greedily except rows labeled stochastic or reservoir. The latter two average exactly over their distributions. The control query precedes the terminal query by 20 frames.

| Policy | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| A0 | 0.615466 | 0.561488 | 0.769168 | 0.749243 |
| A-empty | 0.615512 | 0.563393 | 0.793791 | 0.761606 |
| A4 | 0.614103 | 0.561563 | 0.792555 | 0.760539 |
| A6 | 0.430916 | 0.460994 | 1.025327 | 0.919532 |
| C0 | 0.614074 | 0.561531 | 0.792590 | 0.760614 |
| C2 | 0.715673 | 0.569338 | 0.304863 | 0.631882 |
| A5.masked | 0.611104 | 0.558308 | 0.786565 | 0.757867 |
| A5.empty | 0.613827 | 0.560293 | 0.794731 | 0.759859 |
| A5.fifo | 0.612252 | 0.559385 | 0.793939 | 0.760863 |
| A5.first | 0.612597 | 0.559080 | 0.793888 | 0.761595 |
| A5.spread | 0.612164 | 0.559146 | 0.793586 | 0.760879 |
| A5.diversity | 0.612209 | 0.559248 | 0.793344 | 0.760509 |
| A5.common | 0.611794 | 0.559563 | 0.792901 | 0.761431 |
| A5 | 0.611714 | 0.559440 | 0.793363 | 0.761073 |
| A5.swap | 0.614250 | 0.559947 | 0.788284 | 0.758514 |
| A5.reservoir | 0.612144 | 0.559438 | 0.793679 | 0.761021 |
| A5.stochastic | 0.611714 | 0.559454 | 0.793336 | 0.760938 |
| joint_adapter.masked | 0.621466 | 0.562471 | 0.795978 | 0.760607 |
| joint_adapter.fifo | 0.626846 | 0.562468 | 0.798432 | 0.761160 |
| joint_adapter.first | 0.627776 | 0.562298 | 0.797276 | 0.761135 |
| joint_adapter.spread | 0.627240 | 0.562411 | 0.797337 | 0.761028 |
| joint_adapter.diversity | 0.597871 | 0.562455 | 0.817133 | 0.761080 |
| joint_adapter.common | 0.598579 | 0.562494 | 0.819708 | 0.761076 |
| joint_adapter | 0.588954 | 0.562366 | 0.827334 | 0.761188 |
| joint_adapter.swap | 0.627099 | 0.562735 | 0.806866 | 0.760725 |
| joint_adapter.reservoir | 0.623759 | 0.562385 | 0.801619 | 0.761126 |
| joint_adapter.stochastic | 0.588998 | 0.562396 | 0.827313 | 0.761214 |
| A7.masked | 0.622712 | 0.562972 | 0.795804 | 0.762529 |
| A7.fifo | 0.627237 | 0.562928 | 0.796977 | 0.763164 |
| A7.first | 0.627986 | 0.562788 | 0.795964 | 0.763115 |
| A7.spread | 0.627565 | 0.562876 | 0.796063 | 0.763009 |
| A7.diversity | 0.598114 | 0.562943 | 0.814355 | 0.763085 |
| A7.common | 0.599861 | 0.562962 | 0.816950 | 0.763068 |
| A7 | 0.589120 | 0.562915 | 0.825266 | 0.763313 |
| A7.swap | 0.630743 | 0.563313 | 0.807542 | 0.762815 |
| A7.reservoir | 0.624258 | 0.562867 | 0.800072 | 0.763127 |
| A7.stochastic | 0.589076 | 0.562927 | 0.824966 | 0.763186 |
| joint_empty | 0.618027 | 0.564939 | 0.792376 | 0.764199 |

## Terminal contrasts

Negative values favor the first method. Paired intervals use 20,000 physical-family bootstrap draws conditional on the seeds and fixed swaps. Exploration uses many contrasts without multiplicity correction. Joint updates cost more pair predictions than the frozen reference. C2 also differs in the supervision clocks.

| First minus second | Clean MSE [95% interval] | Distractor MSE [95% interval] |
|---|---:|---:|
| A5 vs A5.empty | -0.002113 [-0.003578, -0.000717] | -0.000853 [-0.002695, +0.000995] |
| A5.common vs A4 | -0.002309 [-0.004839, +0.000063] | -0.002000 [-0.004337, +0.000351] |
| A7 vs joint_empty | -0.028908 [-0.049140, -0.010678] | -0.002023 [-0.003549, -0.000542] |
| A7 vs joint_adapter | +0.000166 [-0.002565, +0.002753] | +0.000550 [-0.000330, +0.001530] |
| A7.common vs joint_adapter.common | +0.001282 [-0.000421, +0.003099] | +0.000468 [-0.000366, +0.001403] |
| joint_adapter vs C0 | -0.025120 [-0.046388, -0.005796] | +0.000835 [+0.000570, +0.001100] |
| joint_adapter.common vs A4 | -0.015523 [-0.033979, +0.000980] | +0.000931 [+0.000672, +0.001195] |
| A7 vs C2 | -0.126554 [-0.169043, -0.094057] | -0.006423 [-0.009316, -0.003629] |
| A7 vs C0 | -0.024954 [-0.045691, -0.006220] | +0.001384 [+0.000441, +0.002435] |
| A5 vs A0 | -0.003752 [-0.006089, -0.001547] | -0.002048 [-0.004879, +0.000797] |
| A5 vs A-empty | -0.003798 [-0.006505, -0.001228] | -0.003953 [-0.006775, -0.001261] |
| A5 vs A4 | -0.002388 [-0.004987, +0.000037] | -0.002123 [-0.004370, +0.000101] |
| A5 vs A6 | +0.180799 [+0.131909, +0.225181] | +0.098446 [+0.058423, +0.139330] |
| A5 vs A5.fifo | -0.000538 [-0.000907, -0.000179] | +0.000055 [-0.000164, +0.000279] |
| A5 vs A5.reservoir | -0.000430 [-0.000680, -0.000177] | +0.000002 [-0.000224, +0.000228] |
| A5 vs A5.first | -0.000883 [-0.001363, -0.000402] | +0.000360 [+0.000031, +0.000684] |
| A5 vs A5.spread | -0.000450 [-0.000770, -0.000125] | +0.000294 [+0.000063, +0.000531] |
| A5 vs A5.diversity | -0.000494 [-0.000900, -0.000099] | +0.000192 [-0.000221, +0.000616] |
| A5 vs A5.masked | +0.000610 [-0.000335, +0.001536] | +0.001132 [+0.000279, +0.002120] |
| A5 vs A5.swap | -0.002535 [-0.003546, -0.001521] | -0.000507 [-0.001686, +0.000812] |
| A5 vs A5.common | -0.000079 [-0.000382, +0.000240] | -0.000124 [-0.000444, +0.000188] |
| A5 vs A5.stochastic | +0.000000 [-0.000154, +0.000165] | -0.000014 [-0.000085, +0.000058] |
| joint_adapter vs A0 | -0.026511 [-0.048625, -0.006525] | +0.000878 [-0.002244, +0.003743] |
| joint_adapter vs A-empty | -0.026558 [-0.047675, -0.007498] | -0.001027 [-0.002473, +0.000397] |
| joint_adapter vs A4 | -0.025148 [-0.046413, -0.005841] | +0.000803 [+0.000533, +0.001078] |
| joint_adapter vs A6 | +0.158039 [+0.116505, +0.195197] | +0.101372 [+0.061783, +0.141562] |
| joint_adapter vs joint_adapter.fifo | -0.037891 [-0.059738, -0.018276] | -0.000102 [-0.000287, +0.000067] |
| joint_adapter vs joint_adapter.reservoir | -0.034805 [-0.054325, -0.017265] | -0.000020 [-0.000152, +0.000110] |
| joint_adapter vs joint_adapter.first | -0.038822 [-0.060345, -0.019189] | +0.000068 [-0.000151, +0.000273] |
| joint_adapter vs joint_adapter.spread | -0.038286 [-0.059862, -0.018882] | -0.000045 [-0.000257, +0.000152] |
| joint_adapter vs joint_adapter.diversity | -0.008916 [-0.014185, -0.003897] | -0.000089 [-0.000280, +0.000096] |
| joint_adapter vs joint_adapter.masked | -0.032512 [-0.054219, -0.012858] | -0.000105 [-0.000406, +0.000197] |
| joint_adapter vs joint_adapter.swap | -0.038144 [-0.062567, -0.015379] | -0.000369 [-0.000766, +0.000039] |
| joint_adapter vs joint_adapter.common | -0.009625 [-0.015513, -0.004307] | -0.000128 [-0.000290, +0.000027] |
| joint_adapter vs joint_adapter.stochastic | -0.000043 [-0.000132, +0.000046] | -0.000031 [-0.000108, +0.000044] |
| A7 vs A0 | -0.026346 [-0.048071, -0.007043] | +0.001427 [-0.001906, +0.004603] |
| A7 vs A-empty | -0.026392 [-0.046936, -0.007984] | -0.000477 [-0.001994, +0.001057] |
| A7 vs A4 | -0.024983 [-0.045715, -0.006283] | +0.001352 [+0.000362, +0.002448] |
| A7 vs A6 | +0.158204 [+0.116426, +0.195752] | +0.101922 [+0.062355, +0.141991] |
| A7 vs A7.fifo | -0.038117 [-0.059639, -0.018852] | -0.000013 [-0.000169, +0.000136] |
| A7 vs A7.reservoir | -0.035138 [-0.054663, -0.017852] | +0.000048 [-0.000102, +0.000195] |
| A7 vs A7.first | -0.038866 [-0.060513, -0.019601] | +0.000127 [-0.000116, +0.000365] |
| A7 vs A7.spread | -0.038445 [-0.059870, -0.019383] | +0.000039 [-0.000169, +0.000243] |
| A7 vs A7.diversity | -0.008994 [-0.014458, -0.003810] | -0.000027 [-0.000220, +0.000162] |
| A7 vs A7.masked | -0.033592 [-0.055383, -0.014033] | -0.000057 [-0.000370, +0.000258] |
| A7 vs A7.swap | -0.041623 [-0.067384, -0.018464] | -0.000398 [-0.000858, +0.000078] |
| A7 vs A7.common | -0.010741 [-0.015905, -0.006341] | -0.000046 [-0.000228, +0.000134] |
| A7 vs A7.stochastic | +0.000044 [-0.000188, +0.000280] | -0.000012 [-0.000083, +0.000064] |

## v5b

Hardware NVIDIA RTX PRO 6000 Blackwell Server Edition, NVIDIA RTX PRO 6000 Blackwell Server Edition, NVIDIA RTX PRO 6000 Blackwell Server Edition. Maximum absolute difference between compact and directly decoded pair costs was 1.55e-06. Each arm uses 1,056 persistent bytes for two slots beyond the common recent window. No simulator calls.

Incremental training costs exclude A0 pretraining for A5 and the A4 initialization for joint arms. The padded column includes invalid padded pairs computed and discarded. Synchronized runtimes are medians across the three jobs.

| Stage | Parameters | Updates | Recent predictor | Feasible adapter calls | Padded calls | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| A5 empty | 494,080 | 2,700 | 2,880 | 172,800 | 172,800 | 15.27 |
| A5 shared | 494,080 | 2,700 | 2,880 | 172,800 | 172,800 | 7.35 |
| A5 costs | 0 | 0 | 2,880 | 3,541,392 | 3,968,640 | 0.22 |
| A5 selector | 329,985 | 1,350 | 0 | 0 | 0 | 89.47 |
| joint_adapter joint | 897,537 | 1,350 | 86,400 | 106,241,760 | 119,059,200 | 100.89 |
| A7 joint | 1,234,433 | 1,350 | 86,400 | 106,241,760 | 119,059,200 | 101.06 |
| joint_empty joint | 904,448 | 1,350 | 86,400 | 86,400 | 86,400 | 0.82 |

Median latency in milliseconds per batch of 96. Selection spans the stream. Prediction excludes the final projection into observation space. Compare hardware before interpreting runtime differences.

| Arm | Reader | Selector |
|---|---:|---:|
| A5 | 0.446 | 18.610 |
| joint_adapter | 0.442 | 18.518 |
| A7 | 0.445 | 18.491 |
| joint_empty | 0.445 | 0.000 |

## v5c

Hardware NVIDIA RTX PRO 6000 Blackwell Server Edition, NVIDIA RTX PRO 6000 Blackwell Server Edition, NVIDIA RTX PRO 6000 Blackwell Server Edition. Maximum absolute difference between compact and directly decoded pair costs was 1.79e-06. Each arm uses 1,056 persistent bytes for two slots beyond the common recent window. No simulator calls.

Incremental training costs exclude A0 pretraining for A5 and the A4 initialization for joint arms. The padded column includes invalid padded pairs computed and discarded. Synchronized runtimes are medians across the three jobs.

| Stage | Parameters | Updates | Recent predictor | Feasible adapter calls | Padded calls | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| A5 empty | 494,080 | 2,700 | 2,880 | 172,800 | 172,800 | 15.37 |
| A5 shared | 494,080 | 2,700 | 2,880 | 172,800 | 172,800 | 7.28 |
| A5 costs | 0 | 0 | 2,880 | 3,541,392 | 3,968,640 | 0.21 |
| A5 selector | 329,985 | 1,350 | 0 | 0 | 0 | 89.43 |
| joint_adapter joint | 897,537 | 1,350 | 86,400 | 106,241,760 | 119,059,200 | 100.99 |
| A7 joint | 1,234,433 | 1,350 | 86,400 | 106,241,760 | 119,059,200 | 101.15 |
| joint_empty joint | 904,448 | 1,350 | 86,400 | 86,400 | 86,400 | 0.83 |

Median latency in milliseconds per batch of 96. Selection spans the stream. Prediction excludes the final projection into observation space. Compare hardware before interpreting runtime differences.

| Arm | Reader | Selector |
|---|---:|---:|
| A5 | 0.441 | 18.414 |
| joint_adapter | 0.435 | 18.211 |
| A7 | 0.433 | 18.250 |
| joint_empty | 0.437 | 0.000 |
