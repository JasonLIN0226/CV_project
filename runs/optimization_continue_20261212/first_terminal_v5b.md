# PushT continued supervision versus exact DP · Interim seed grid

Frozen reader seeds 17 crossed with selector seeds 17, 29 and 43. The primary comparison is **B3 minus B0_more** with final-query feedback, using greedy forecast MSE averaged over +6 and +12. Mixed feedback is secondary. A negative difference favors DP. Robot success was not measured.

| Development set | Feedback | B3 minus B0_more, final MSE [95%] | B4 minus B0_more [95%] |
|---|---|---:|---:|
| Clean | Final query only | +0.00207 [-0.00058, +0.00477] | +0.00250 [+0.00028, +0.00474] |

All methods use one objective-specific supervised checkpoint (B0) per seed pair. B0_more continues cross-entropy training on its reconstructed final soft-label dataset. B3 optimizes exact expected prediction loss at temperature 1. B4 anneals from 1 to 0.1. All final checkpoints deploy greedily on the same CPU evaluator. The stochastic column uses the final training temperature. Differences include both training targets and state coverage.

A cell favors B3 only when the paired interval lies below zero. Check B3 against unchanged B0 separately, since both continuations can worsen the starting forecast.

Intervals use 20,000 paired resamples of 32 development families. Each family averages three siblings and all matched seeds. Intervals condition on these fits, with no adjustment for multiple comparisons. [Protocol](protocol.md) · [Seed and family details](first_terminal_v5b.json)

## Clean · Final query only

| Arm | Final MSE | Early MSE | Mixed MSE | Cue kept | Stochastic final MSE |
|---|---:|---:|---:|---:|---:|
| B0 | 0.42064 | 0.90201 | 0.66133 | 100.00% | 0.59115 |
| B0_more | 0.42097 | 0.90317 | 0.66207 | 100.00% | 0.59557 |
| B3 | 0.42304 | 0.90325 | 0.66315 | 100.00% | 0.42245 |
| B4 | 0.42347 | 0.90288 | 0.66318 | 100.00% | 0.42338 |

| Contrast | Final MSE change [95%] | Early MSE change [95%] | Cue rate change [95%] |
|---|---:|---:|---:|
| B3 − B0_more | +0.00207 [-0.00058, +0.00477] | +0.00008 [-0.00326, +0.00337] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0_more | +0.00250 [+0.00028, +0.00474] | -0.00028 [-0.00469, +0.00446] | +0.00000 [+0.00000, +0.00000] |
| B0_more − B0 | +0.00033 [-0.00178, +0.00243] | +0.00116 [-0.00179, +0.00424] | +0.00000 [+0.00000, +0.00000] |
| B3 − B0 | +0.00240 [+0.00024, +0.00473] | +0.00124 [-0.00095, +0.00352] | +0.00000 [+0.00000, +0.00000] |
| B4 − B0 | +0.00283 [+0.00049, +0.00524] | +0.00087 [-0.00210, +0.00417] | +0.00000 [+0.00000, +0.00000] |

#### Deployment sensitivity

The same weights are rescored at each temperature. Values are final MSE changes against continued supervision. The greedy column remains primary.

| Contrast | Temperature 1 | Temperature 0.3 | Temperature 0.1 | Greedy |
|---|---:|---:|---:|---:|
| B3 − B0_more | -0.17313 [-0.21442, -0.12993] | +0.00281 [-0.00153, +0.00734] | +0.00186 [-0.00093, +0.00472] | +0.00207 [-0.00058, +0.00477] |
| B4 − B0_more | -0.17278 [-0.21377, -0.12990] | +0.00337 [-0.00070, +0.00780] | +0.00228 [-0.00010, +0.00472] | +0.00250 [+0.00028, +0.00474] |

## Additional training after B0

The matched budget counts selector linear multiply–accumulates (MACs), within half a supervised pool. It excludes optimizer arithmetic, non-linear operations, cached reader tables and data movement. B0 reconstruction verifies the archived checkpoint and is excluded from additional fit times. Training hardware and update counts differ.

| Arm | Training device | Mean updates | Mean selector MACs | Mean seconds |
|---|---|---:|---:|---:|
| B0_more | CPU | 42,055.0 | 110,094,292,129,536 | 417.56 |
| B3 | NVIDIA L40S | 1,350.0 | 110,094,291,763,200 | 154.94 |
| B4 | NVIDIA L40S | 1,350.0 | 110,094,291,763,200 | 154.67 |

Largest absolute change in a greedy final MSE from GPU to CPU scoring was 0.
