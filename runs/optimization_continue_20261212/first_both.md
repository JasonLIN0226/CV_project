# PushT continued supervision versus exact DP · Interim seed grid

Reader seeds 17. Selector seeds 17, 29 and 43. The primary comparison is **B3 minus B0_more** with final-query feedback, using greedy forecast MSE averaged over +6 and +12. Mixed feedback is secondary. A negative difference favors DP. Robot success was not measured.

| Development set | Feedback | B3 minus B0_more, final MSE [95%] | B4 minus B0_more [95%] |
|---|---|---:|---:|
| Clean | Final query only | +0.00207 [-0.00058, +0.00477] | +0.00250 [+0.00028, +0.00474] |
| Distractors | Final query only | -0.00087 [-0.00650, +0.00487] | -0.00177 [-0.00765, +0.00412] |
| Clean | Mixed feedback | -0.02084 [-0.03834, -0.00266] | -0.04692 [-0.06649, -0.02834] |
| Distractors | Mixed feedback | -0.03362 [-0.04977, -0.01848] | -0.04470 [-0.06109, -0.02914] |

All methods use one objective-specific supervised checkpoint (B0) per seed pair. B0_more continues cross-entropy training on its reconstructed final soft-label dataset. B3 optimizes exact expected prediction loss at temperature 1. B4 anneals from 1 to 0.1. All final checkpoints deploy greedily on the same CPU evaluator. The stochastic column uses the final training temperature. Differences include both training targets and state coverage.

A cell favors B3 only when the paired interval lies below zero. Check B3 against unchanged B0 separately, since both continuations can worsen the starting forecast.

Intervals use 20,000 paired resamples of 32 development families. Each family averages three siblings and all matched seeds. Intervals condition on these fits, with no adjustment for multiple comparisons. [Protocol](protocol.md) · [Seed and family details](first_both.json)

## Clean · Final query only

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.42064 | 0.90201 | 0.66133 | 100.00% | 0.59115 |
| B0_more | 0.42097 | 0.90317 | 0.66207 | 100.00% | 0.59557 |
| B3 | 0.42304 | 0.90325 | 0.66315 | 100.00% | 0.42245 |
| B4 | 0.42347 | 0.90288 | 0.66318 | 100.00% | 0.42338 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | +0.00207 [-0.00058, +0.00477] | +0.00008 [-0.00326, +0.00337] | +0.00108 [-0.00096, +0.00309] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0_more | +0.00250 [+0.00028, +0.00474] | -0.00028 [-0.00469, +0.00446] | +0.00111 [-0.00112, +0.00346] | +0.00000 [+0.00000, +0.00000] |
| B0_more − B0 | +0.00033 [-0.00178, +0.00243] | +0.00116 [-0.00179, +0.00424] | +0.00074 [-0.00100, +0.00255] | +0.00000 [+0.00000, +0.00000] |
| B3 − B0 | +0.00240 [+0.00024, +0.00473] | +0.00124 [-0.00095, +0.00352] | +0.00182 [+0.00032, +0.00341] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0 | +0.00283 [+0.00049, +0.00524] | +0.00087 [-0.00210, +0.00417] | +0.00185 [-0.00011, +0.00395] | +0.00000 [+0.00000, +0.00000] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.17313 [-0.21442, -0.12993] | +0.00281 [-0.00153, +0.00734] | +0.00186 [-0.00093, +0.00472] | +0.00207 [-0.00058, +0.00477] |
| B4 − B0_more | -0.17278 [-0.21377, -0.12990] | +0.00337 [-0.00070, +0.00780] | +0.00228 [-0.00010, +0.00472] | +0.00250 [+0.00028, +0.00474] |

## Distractors · Final query only

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.38629 | 1.11681 | 0.75155 | 99.65% | 0.54792 |
| B0_more | 0.38416 | 1.11077 | 0.74746 | 99.65% | 0.55033 |
| B3 | 0.38329 | 1.12831 | 0.75580 | 100.00% | 0.38356 |
| B4 | 0.38238 | 1.12807 | 0.75522 | 100.00% | 0.38248 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.00087 [-0.00650, +0.00487] | +0.01753 [+0.01159, +0.02388] | +0.00833 [+0.00408, +0.01293] | +0.00347 [+0.00000, +0.01042] |
| B4 − B0_more | -0.00177 [-0.00765, +0.00412] | +0.01730 [+0.01055, +0.02486] | +0.00776 [+0.00302, +0.01280] | +0.00347 [+0.00000, +0.01042] |
| B0_more − B0 | -0.00213 [-0.00616, +0.00199] | -0.00603 [-0.01223, -0.00005] | -0.00408 [-0.00740, -0.00085] | +0.00000 [+0.00000, +0.00000] |
| B3 − B0 | -0.00300 [-0.00775, +0.00193] | +0.01150 [+0.00532, +0.01820] | +0.00425 [+0.00012, +0.00875] | +0.00347 [+0.00000, +0.01042] |
| B4 − B0 | -0.00391 [-0.00856, +0.00089] | +0.01126 [+0.00409, +0.01934] | +0.00368 [-0.00099, +0.00895] | +0.00347 [+0.00000, +0.01042] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.16677 [-0.20769, -0.12532] | -0.00585 [-0.01480, +0.00297] | -0.00211 [-0.00818, +0.00409] | -0.00087 [-0.00650, +0.00487] |
| B4 − B0_more | -0.16791 [-0.20892, -0.12643] | -0.00696 [-0.01574, +0.00167] | -0.00324 [-0.00946, +0.00299] | -0.00177 [-0.00765, +0.00412] |

## Clean · Mixed feedback

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.51367 | 0.76906 | 0.64136 | 56.94% | 0.61165 |
| B0_more | 0.52755 | 0.76182 | 0.64468 | 53.47% | 0.61277 |
| B3 | 0.50671 | 0.77659 | 0.64165 | 61.46% | 0.50507 |
| B4 | 0.48063 | 0.81429 | 0.64746 | 68.40% | 0.48077 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.02084 [-0.03834, -0.00266] | +0.01477 [-0.00770, +0.03583] | -0.00304 [-0.01158, +0.00546] | +0.07986 [+0.01736, +0.13889] |
| B4 − B0_more | -0.04692 [-0.06649, -0.02834] | +0.05247 [+0.02938, +0.07725] | +0.00277 [-0.00339, +0.00912] | +0.14931 [+0.07986, +0.21875] |
| B0_more − B0 | +0.01388 [+0.00117, +0.02643] | -0.00724 [-0.01806, +0.00348] | +0.00332 [-0.00226, +0.00956] | -0.03472 [-0.07639, +0.00694] |
| B3 − B0 | -0.00696 [-0.02535, +0.01305] | +0.00753 [-0.01528, +0.03013] | +0.00029 [-0.01026, +0.01269] | +0.04514 [-0.02083, +0.11111] |
| B4 − B0 | -0.03303 [-0.05362, -0.01297] | +0.04523 [+0.02200, +0.06996] | +0.00610 [-0.00068, +0.01373] | +0.11458 [+0.03819, +0.19444] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.10770 [-0.14857, -0.06655] | -0.02316 [-0.03957, -0.00589] | -0.02131 [-0.03779, -0.00395] | -0.02084 [-0.03834, -0.00266] |
| B4 − B0_more | -0.13216 [-0.17266, -0.09025] | -0.04779 [-0.06732, -0.02913] | -0.04724 [-0.06632, -0.02884] | -0.04692 [-0.06649, -0.02834] |

## Distractors · Mixed feedback

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.43082 | 1.04077 | 0.73580 | 81.94% | 0.55627 |
| B0_more | 0.43975 | 1.03980 | 0.73978 | 78.47% | 0.55713 |
| B3 | 0.40613 | 1.05911 | 0.73262 | 89.93% | 0.40678 |
| B4 | 0.39505 | 1.07048 | 0.73277 | 94.10% | 0.39516 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Mixed MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.03362 [-0.04977, -0.01848] | +0.01931 [+0.01014, +0.02957] | -0.00716 [-0.01350, -0.00114] | +0.11458 [+0.07292, +0.15972] |
| B4 − B0_more | -0.04470 [-0.06109, -0.02914] | +0.03068 [+0.01802, +0.04377] | -0.00701 [-0.01493, +0.00105] | +0.15625 [+0.10069, +0.21528] |
| B0_more − B0 | +0.00894 [-0.00518, +0.02488] | -0.00098 [-0.01105, +0.00804] | +0.00398 [-0.00037, +0.00825] | -0.03472 [-0.09028, +0.02083] |
| B3 − B0 | -0.02469 [-0.03733, -0.01254] | +0.01833 [+0.00801, +0.02913] | -0.00318 [-0.00904, +0.00266] | +0.07986 [+0.03472, +0.13194] |
| B4 − B0 | -0.03576 [-0.05312, -0.01975] | +0.02971 [+0.01823, +0.04217] | -0.00303 [-0.01230, +0.00575] | +0.12153 [+0.05208, +0.19097] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.15035 [-0.19106, -0.10958] | -0.03345 [-0.04863, -0.01913] | -0.03062 [-0.04683, -0.01558] | -0.03362 [-0.04977, -0.01848] |
| B4 − B0_more | -0.16060 [-0.19880, -0.12271] | -0.04438 [-0.06000, -0.03010] | -0.04182 [-0.05819, -0.02676] | -0.04470 [-0.06109, -0.02914] |

## Additional training after B0

The matched budget counts selector linear multiply–accumulates (MACs), within half a supervised pool. It excludes optimizer arithmetic, non-linear operations, cached reader tables and data movement. Each fit verifies its designated B0 checkpoint. B0 training and reconstruction are excluded from additional fit times. Hardware and update counts differ.

| Arm | Training device | Mean updates | Mean selector MACs | Mean seconds |
|---|---|---:|---:|---:|
| B0_more | CPU | 42,055.0 | 110,094,292,129,536 | 510.66 |
| B3 | NVIDIA L40S | 1,350.0 | 110,094,291,763,200 | 155.21 |
| B4 | NVIDIA L40S | 1,350.0 | 110,094,291,763,200 | 155.09 |

Largest absolute change in a greedy final MSE from GPU to CPU scoring was 0.
