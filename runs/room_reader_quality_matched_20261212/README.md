# Reader quality and the choice of supervision on AI2-THOR

Both policies optimize terminal loss by exact DP. One target uses measured command outcomes. The other imitates the frozen reader’s full-prefix forecast. All selectors see the same original RGB features. Each alternative reader uses only a single image at a time, with no development-room calibration.

[Protocol](protocol.md) · [All training and readout combinations, seeds and rooms](summary.json)

## Reader quality

View metrics use the 48 designated-site camera slots in each room. Full-prefix metrics use every available visit to the requested site. Brier scores are squared probability errors. Lower is better. The difference subtracts the original RGB reader.

| Task | Reader | View Brier | Difference [95%] | View accuracy | Full Brier | Full success |
|---|---|---:|---:|---:|---:|---:|
| Cabinets and drawers | rgb | 0.2862 | — | 66.11% | 0.2587 | 66.76% |
| Cabinets and drawers | early | 0.2459 | -0.0403 [-0.1243, +0.0207] | 58.89% | 0.2458 | 55.83% |
| Cabinets and drawers | flip | 0.2749 | -0.0113 [-0.0297, +0.0127] | 63.06% | 0.2627 | 62.41% |
| Cabinets and drawers | platt | 0.2170 | -0.0691 [-0.1263, -0.0304] | 66.11% | 0.2155 | 66.11% |
| Switches and appliances | rgb | 0.2560 | — | 52.22% | 0.2547 | 54.35% |
| Switches and appliances | early | 0.2498 | -0.0062 [-0.0125, +0.0001] | 52.22% | 0.2499 | 52.04% |
| Switches and appliances | flip | 0.2417 | -0.0143 [-0.0347, -0.0004] | 54.17% | 0.2413 | 53.70% |
| Switches and appliances | platt | 0.2457 | -0.0103 [-0.0187, -0.0035] | 52.22% | 0.2461 | 53.15% |

## Shared random initialization

Training and deployment use the same reader within each row. Gaps are observed minus imitation. Positive success gaps in percentage points and negative Brier gaps favor observed outcomes.

| Task | Reader | Observed success | Imitation success | Gap [95%] | Observed Brier | Imitation Brier | Gap [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Cabinets and drawers | rgb | 59.68% | 60.74% | -1.06 [-3.52, +2.41] | 0.2954 | 0.2954 | +0.0001 [-0.0223, +0.0192] |
| Cabinets and drawers | early | 56.20% | 57.08% | -0.88 [-2.45, +0.14] | 0.2468 | 0.2478 | -0.0011 [-0.0029, +0.0005] |
| Cabinets and drawers | flip | 58.24% | 59.03% | -0.79 [-2.69, +0.93] | 0.2751 | 0.2697 | +0.0053 [-0.0132, +0.0315] |
| Cabinets and drawers | platt | 58.84% | 59.44% | -0.60 [-2.73, +1.34] | 0.2316 | 0.2264 | +0.0053 [-0.0027, +0.0138] |
| Switches and appliances | rgb | 52.78% | 52.04% | +0.74 [+0.00, +2.22] | 0.2457 | 0.2572 | -0.0115 [-0.0212, -0.0017] |
| Switches and appliances | early | 51.67% | 51.57% | +0.09 [-2.22, +3.06] | 0.2497 | 0.2501 | -0.0004 [-0.0008, -0.0001] |
| Switches and appliances | flip | 50.56% | 51.30% | -0.74 [-2.78, +0.56] | 0.2417 | 0.2404 | +0.0013 [-0.0004, +0.0036] |
| Switches and appliances | platt | 53.89% | 52.04% | +1.85 [-0.56, +6.11] | 0.2448 | 0.2467 | -0.0020 [-0.0042, -0.0001] |

### Change in success gap relative to original RGB

Training alone fixes the deployment reader. Readout alone fixes every retained path. The interaction is the overall shift minus those two contributions. All values are percentage points.

| Task | Reader | Overall [95%] | Training alone [95%] | Readout alone [95%] | Interaction [95%] |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | early | +0.19 [-4.91, +3.47] | -2.41 [-9.77, +3.19] | +0.19 [-2.69, +2.73] | +2.41 [-3.19, +8.06] |
| Cabinets and drawers | flip | +0.28 [-2.96, +2.92] | -0.09 [-4.49, +3.56] | +0.79 [-1.53, +3.70] | -0.42 [-2.96, +2.82] |
| Cabinets and drawers | platt | +0.46 [-2.73, +3.61] | +0.60 [-2.59, +3.80] | -0.28 [-0.83, +0.00] | +0.14 [-0.14, +0.56] |
| Switches and appliances | early | -0.65 [-2.50, +0.93] | +0.19 [-0.56, +1.11] | -2.22 [-4.44, +0.19] | +1.39 [-1.48, +4.17] |
| Switches and appliances | flip | -1.48 [-3.33, +0.00] | -0.19 [-0.56, +0.00] | -0.56 [-2.22, +0.56] | -0.74 [-2.78, +0.56] |
| Switches and appliances | platt | +1.11 [-0.56, +3.89] | +1.11 [-0.56, +3.89] | -0.19 [-0.56, +0.00] | +0.19 [+0.00, +0.56] |

## Shared supervised initialization

Training and deployment use the same reader within each row. Gaps are observed minus imitation. Positive success gaps in percentage points and negative Brier gaps favor observed outcomes.

| Task | Reader | Observed success | Imitation success | Gap [95%] | Observed Brier | Imitation Brier | Gap [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Cabinets and drawers | rgb | 58.75% | 62.92% | -4.17 [-6.81, -1.67] | 0.3124 | 0.2938 | +0.0186 [-0.0045, +0.0446] |
| Cabinets and drawers | early | 55.97% | 56.71% | -0.74 [-4.54, +3.33] | 0.2469 | 0.2461 | +0.0008 [-0.0024, +0.0037] |
| Cabinets and drawers | flip | 57.08% | 58.66% | -1.57 [-4.07, +1.34] | 0.2795 | 0.2795 | -0.0000 [-0.0301, +0.0288] |
| Cabinets and drawers | platt | 59.35% | 60.14% | -0.79 [-1.67, +0.00] | 0.2290 | 0.2265 | +0.0025 [-0.0046, +0.0092] |
| Switches and appliances | rgb | 52.78% | 52.04% | +0.74 [-0.56, +2.78] | 0.2496 | 0.2544 | -0.0048 [-0.0115, +0.0018] |
| Switches and appliances | early | 50.56% | 51.76% | -1.20 [-4.72, +2.22] | 0.2499 | 0.2500 | -0.0001 [-0.0007, +0.0004] |
| Switches and appliances | flip | 51.76% | 52.96% | -1.20 [-2.50, +0.00] | 0.2406 | 0.2406 | -0.0000 [-0.0006, +0.0005] |
| Switches and appliances | platt | 52.87% | 51.94% | +0.93 [-1.30, +3.89] | 0.2446 | 0.2465 | -0.0018 [-0.0042, +0.0004] |

### Change in success gap relative to original RGB

Training alone fixes the deployment reader. Readout alone fixes every retained path. The interaction is the overall shift minus those two contributions. All values are percentage points.

| Task | Reader | Overall [95%] | Training alone [95%] | Readout alone [95%] | Interaction [95%] |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | early | +3.43 [+0.00, +7.55] | +1.94 [-3.47, +7.36] | +0.37 [-1.53, +2.27] | +1.11 [-4.17, +5.74] |
| Cabinets and drawers | flip | +2.59 [-0.93, +7.31] | +0.74 [-3.06, +5.37] | +2.08 [+0.28, +4.03] | -0.23 [-2.96, +1.67] |
| Cabinets and drawers | platt | +3.38 [+0.42, +5.88] | +3.38 [+0.42, +5.88] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Switches and appliances | early | -1.94 [-5.37, +2.22] | -1.76 [-4.44, +1.30] | -0.93 [-3.89, +2.04] | +0.74 [-1.11, +2.78] |
| Switches and appliances | flip | -1.94 [-4.91, +0.37] | -2.69 [-5.65, -0.37] | +0.74 [-0.93, +2.78] | +0.00 [-2.13, +1.94] |
| Switches and appliances | platt | +0.19 [-0.74, +1.11] | +0.19 [-0.74, +1.11] | -0.37 [-1.11, +0.00] | +0.37 [+0.00, +1.11] |

Physical success uses 120 previously measured transitions. The 720 requests per task and seed share five development kitchens. Intervals use all 3,125 paired bootstrap draws of those kitchens, conditional on seeds 17, 29 and 43. They are exploratory and unadjusted for multiple comparisons. Both supervised-start policies inherit outcome labels from their common checkpoint.
