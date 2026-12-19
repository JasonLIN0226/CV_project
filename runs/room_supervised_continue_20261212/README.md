# Does exact DP beat continued supervision on AI2-THOR?

The primary comparison is **Exact DP minus Matched CE on final-query success**. Positive success differences favor the first method. Lower Brier scores are better.

| Task | DP − matched CE, points [95%] | DP − B0 [95%] | Matched CE − B0 [95%] |
|---|---:|---:|---:|
| Cabinets and drawers | -4.58 [-7.08, -1.94] | -4.91 [-6.57, -3.66] | -0.32 [-2.69, +1.71] |
| Switches and appliances | +1.20 [-0.37, +3.61] | +0.93 [+0.00, +2.41] | -0.28 [-1.39, +0.56] |

All three continuations start at the same supervised selector (B0) within each task, seed and feedback schedule. Each uses fresh AdamW state, the frozen RGB reader and greedy deployment on the same recorded transitions. Exact DP differentiates expected prediction loss through the selector’s own future decisions. Both cross-entropy (CE) controls reuse the final B0 training set with fixed-survivor soft labels. This comparison jointly changes the training target and the memory states receiving weight.

Intervals use all 3,125 ordered paired resamples of five development kitchens after averaging the three seed-matched differences within each room. They condition on these seeds and are unadjusted across comparisons. [Protocol](protocol.md) · [Room and seed results](summary.json)

## Final query only (primary)

| Task | Selector | Success | Final Brier | Early Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 58.75% | 0.31240 | 0.29608 | 66.67% |
| Cabinets and drawers | Matched CE | 63.33% | 0.28473 | 0.28230 | 66.67% |
| Cabinets and drawers | Original-batch CE | 62.73% | 0.27359 | 0.27699 | 66.67% |
| Cabinets and drawers | B0 | 63.66% | 0.28331 | 0.28231 | 66.67% |
| Switches and appliances | Exact DP | 52.78% | 0.24961 | 0.25628 | 39.63% |
| Switches and appliances | Matched CE | 51.57% | 0.25190 | 0.25684 | 37.50% |
| Switches and appliances | Original-batch CE | 52.13% | 0.25345 | 0.25743 | 40.46% |
| Switches and appliances | B0 | 51.85% | 0.25273 | 0.25695 | 36.85% |

| Task | First minus second | Success, points [95%] | Final Brier [95%] | Early Brier [95%] |
|---|---|---:|---:|---:|
| Cabinets and drawers | Exact DP − Matched CE | -4.58 [-7.08, -1.94] | +0.02767 [+0.00377, +0.06074] | +0.01378 [-0.00058, +0.03237] |
| Cabinets and drawers | Exact DP − Original-batch CE | -3.98 [-7.87, +1.94] | +0.03881 [-0.00621, +0.07803] | +0.01908 [-0.00818, +0.04364] |
| Cabinets and drawers | Exact DP − B0 | -4.91 [-6.57, -3.66] | +0.02909 [+0.00603, +0.05215] | +0.01377 [+0.00067, +0.02560] |
| Cabinets and drawers | Matched CE − B0 | -0.32 [-2.69, +1.71] | +0.00142 [-0.01652, +0.02496] | -0.00001 [-0.00958, +0.01142] |
| Cabinets and drawers | Original-batch CE − B0 | -0.93 [-5.60, +2.45] | -0.00972 [-0.02851, +0.01418] | -0.00531 [-0.01734, +0.01039] |
| Switches and appliances | Exact DP − Matched CE | +1.20 [-0.37, +3.61] | -0.00229 [-0.00760, +0.00250] | -0.00056 [-0.00181, +0.00151] |
| Switches and appliances | Exact DP − Original-batch CE | +0.65 [-0.65, +2.22] | -0.00384 [-0.01062, +0.00008] | -0.00115 [-0.00239, +0.00035] |
| Switches and appliances | Exact DP − B0 | +0.93 [+0.00, +2.41] | -0.00312 [-0.00560, -0.00100] | -0.00067 [-0.00115, -0.00009] |
| Switches and appliances | Matched CE − B0 | -0.28 [-1.39, +0.56] | -0.00083 [-0.00471, +0.00250] | -0.00011 [-0.00245, +0.00155] |
| Switches and appliances | Original-batch CE − B0 | +0.28 [-1.67, +2.87] | +0.00072 [-0.00504, +0.00877] | +0.00048 [-0.00140, +0.00237] |

## Mixed feedback (secondary)

| Task | Selector | Success | Final Brier | Early Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 58.52% | 0.31608 | 0.29757 | 66.67% |
| Cabinets and drawers | Matched CE | 62.92% | 0.28600 | 0.28116 | 66.67% |
| Cabinets and drawers | Original-batch CE | 61.81% | 0.28689 | 0.28246 | 66.44% |
| Cabinets and drawers | B0 | 61.71% | 0.28734 | 0.28571 | 66.67% |
| Switches and appliances | Exact DP | 52.59% | 0.24915 | 0.25570 | 42.13% |
| Switches and appliances | Matched CE | 51.94% | 0.24975 | 0.25543 | 40.60% |
| Switches and appliances | Original-batch CE | 53.61% | 0.24484 | 0.25445 | 38.52% |
| Switches and appliances | B0 | 52.13% | 0.24733 | 0.25588 | 36.39% |

| Task | First minus second | Success, points [95%] | Final Brier [95%] | Early Brier [95%] |
|---|---|---:|---:|---:|
| Cabinets and drawers | Exact DP − Matched CE | -4.40 [-7.73, -1.20] | +0.03008 [+0.01200, +0.05097] | +0.01641 [+0.00439, +0.03102] |
| Cabinets and drawers | Exact DP − Original-batch CE | -3.29 [-5.46, -1.11] | +0.02919 [+0.01198, +0.04282] | +0.01511 [+0.00294, +0.02727] |
| Cabinets and drawers | Exact DP − B0 | -3.19 [-4.72, -1.81] | +0.02873 [+0.01494, +0.04381] | +0.01186 [+0.00508, +0.01738] |
| Cabinets and drawers | Matched CE − B0 | +1.20 [-2.55, +5.65] | -0.00134 [-0.03412, +0.02301] | -0.00455 [-0.01668, +0.00526] |
| Cabinets and drawers | Original-batch CE − B0 | +0.09 [-2.27, +2.87] | -0.00045 [-0.02348, +0.01548] | -0.00325 [-0.01351, +0.00700] |
| Switches and appliances | Exact DP − Matched CE | +0.65 [-0.46, +2.22] | -0.00060 [-0.00588, +0.00467] | +0.00028 [-0.00177, +0.00243] |
| Switches and appliances | Exact DP − Original-batch CE | -1.02 [-2.96, +0.93] | +0.00431 [-0.00369, +0.01232] | +0.00126 [-0.00302, +0.00706] |
| Switches and appliances | Exact DP − B0 | +0.46 [-0.56, +2.13] | +0.00182 [-0.00453, +0.00819] | -0.00018 [-0.00205, +0.00170] |
| Switches and appliances | Matched CE − B0 | -0.19 [-0.56, +0.00] | +0.00242 [+0.00099, +0.00415] | -0.00045 [-0.00116, +0.00008] |
| Switches and appliances | Original-batch CE − B0 | +1.48 [+0.28, +2.69] | -0.00249 [-0.00587, +0.00022] | -0.00143 [-0.00592, +0.00122] |

## Training budget after B0

Exact DP and matched CE both use batches of 10,560 candidate pools and gradient clipping at norm 1. Original-batch CE uses up to 1,024 pools per update without clipping. Each fit scores the same number of pools with the same selector multiply–accumulate count (MACs). Extra operations and elapsed times can differ.

| Continuation | Updates | Pools per fit | Selector MACs per fit | Mean seconds per fit |
|---|---:|---:|---:|---:|
| Exact DP | 360 | 3,801,600 | 291,780,403,200 | 8.03 |
| Matched CE | 360 | 3,801,600 | 291,780,403,200 | 6.22 |
| Original-batch CE | 3713 | 3,801,600 | 291,780,403,200 | 9.28 |

All reconstructed B0 weights matched the archived checkpoints exactly. 0 of 12 repeated DP fits changed at least one greedy success outcome relative to the earlier DP run. All contrasts use the new paired fits.
