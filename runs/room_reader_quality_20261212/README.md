# Reader quality and the choice of supervision on AI2-THOR

Both policies optimize terminal loss by exact DP. One target uses measured command outcomes. The other imitates the frozen reader’s full-prefix forecast. All selectors see the same original RGB features. Each alternative reader uses only a single image at a time, with no development-room calibration.

[Protocol](protocol.md) · [All training and readout combinations, seeds and rooms](summary.json)

## Reader quality

View metrics use the 48 designated-site camera slots in each room. Full-prefix metrics use every available visit to the requested site. Brier scores are squared probability errors. Lower is better. The difference subtracts the original RGB reader.

| Task | Reader | View Brier | Difference [95%] | View accuracy | Full Brier | Full success |
|---|---|---:|---:|---:|---:|---:|
| Cabinets and drawers | rgb | 0.2862 | — | 66.11% | 0.2587 | 66.76% |
| Cabinets and drawers | early | 0.2467 | -0.0394 [-0.1246, +0.0227] | 56.39% | 0.2466 | 55.93% |
| Cabinets and drawers | flip | 0.2407 | -0.0455 [-0.0716, -0.0152] | 69.72% | 0.2312 | 67.78% |
| Cabinets and drawers | platt | 0.2170 | -0.0691 [-0.1263, -0.0304] | 66.11% | 0.2155 | 66.11% |
| Switches and appliances | rgb | 0.2560 | — | 52.22% | 0.2547 | 54.35% |
| Switches and appliances | early | 0.2498 | -0.0062 [-0.0123, -0.0001] | 50.56% | 0.2498 | 50.00% |
| Switches and appliances | flip | 0.2433 | -0.0128 [-0.0286, -0.0035] | 56.67% | 0.2432 | 57.31% |
| Switches and appliances | platt | 0.2457 | -0.0103 [-0.0187, -0.0035] | 52.22% | 0.2461 | 53.15% |

## Shared random initialization

Training and deployment use the same reader within each row. Gaps are observed minus imitation. Positive success gaps in percentage points and negative Brier gaps favor observed outcomes.

| Task | Reader | Observed success | Imitation success | Gap [95%] | Observed Brier | Imitation Brier | Gap [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Cabinets and drawers | rgb | 59.68% | 60.74% | -1.06 [-3.52, +2.41] | 0.2954 | 0.2954 | +0.0001 [-0.0223, +0.0192] |
| Cabinets and drawers | early | 56.06% | 53.38% | +2.69 [-0.14, +5.79] | 0.2476 | 0.2481 | -0.0005 [-0.0013, +0.0004] |
| Cabinets and drawers | flip | 61.71% | 60.79% | +0.93 [-1.53, +3.70] | 0.2573 | 0.2511 | +0.0062 [-0.0151, +0.0273] |
| Cabinets and drawers | platt | 58.84% | 59.44% | -0.60 [-2.73, +1.34] | 0.2316 | 0.2264 | +0.0053 [-0.0027, +0.0138] |
| Switches and appliances | rgb | 52.78% | 52.04% | +0.74 [+0.00, +2.22] | 0.2457 | 0.2572 | -0.0115 [-0.0212, -0.0017] |
| Switches and appliances | early | 48.24% | 50.19% | -1.94 [-4.17, +0.37] | 0.2499 | 0.2501 | -0.0002 [-0.0006, +0.0001] |
| Switches and appliances | flip | 54.91% | 54.63% | +0.28 [-4.91, +6.30] | 0.2456 | 0.2418 | +0.0038 [-0.0014, +0.0090] |
| Switches and appliances | platt | 53.89% | 52.04% | +1.85 [-0.56, +6.11] | 0.2448 | 0.2467 | -0.0020 [-0.0042, -0.0001] |

### Change in success gap relative to original RGB

Training alone fixes the deployment reader. Readout alone fixes every retained path. The interaction is the overall shift minus those two contributions. All values are percentage points.

| Task | Reader | Overall [95%] | Training alone [95%] | Readout alone [95%] | Interaction [95%] |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | early | +3.75 [-1.30, +8.43] | +0.37 [-6.25, +5.42] | -0.23 [-3.94, +3.15] | +3.61 [-3.15, +10.28] |
| Cabinets and drawers | flip | +1.99 [-2.87, +6.48] | +3.15 [-1.67, +7.59] | -0.32 [-2.41, +1.34] | -0.83 [-3.38, +1.71] |
| Cabinets and drawers | platt | +0.46 [-2.73, +3.61] | +0.60 [-2.59, +3.80] | -0.28 [-0.83, +0.00] | +0.14 [-0.14, +0.56] |
| Switches and appliances | early | -2.69 [-5.56, +0.19] | +0.37 [-1.30, +1.67] | -1.30 [-3.52, +0.74] | -1.76 [-6.11, +1.85] |
| Switches and appliances | flip | -0.46 [-4.91, +4.07] | +0.74 [-2.22, +3.70] | -0.37 [-2.22, +1.11] | -0.83 [-3.80, +2.41] |
| Switches and appliances | platt | +1.11 [-0.56, +3.89] | +1.11 [-0.56, +3.89] | -0.19 [-0.56, +0.00] | +0.19 [+0.00, +0.56] |

## Shared supervised initialization

Training and deployment use the same reader within each row. Gaps are observed minus imitation. Positive success gaps in percentage points and negative Brier gaps favor observed outcomes.

| Task | Reader | Observed success | Imitation success | Gap [95%] | Observed Brier | Imitation Brier | Gap [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| Cabinets and drawers | rgb | 58.75% | 62.92% | -4.17 [-6.81, -1.67] | 0.3124 | 0.2938 | +0.0186 [-0.0045, +0.0446] |
| Cabinets and drawers | early | 56.16% | 53.70% | +2.45 [-2.08, +6.71] | 0.2481 | 0.2477 | +0.0003 [-0.0014, +0.0018] |
| Cabinets and drawers | flip | 58.56% | 61.11% | -2.55 [-4.40, -0.42] | 0.2763 | 0.2596 | +0.0167 [+0.0028, +0.0306] |
| Cabinets and drawers | platt | 59.35% | 60.14% | -0.79 [-1.67, +0.00] | 0.2290 | 0.2265 | +0.0025 [-0.0046, +0.0092] |
| Switches and appliances | rgb | 52.78% | 52.04% | +0.74 [-0.56, +2.78] | 0.2496 | 0.2544 | -0.0048 [-0.0115, +0.0018] |
| Switches and appliances | early | 49.72% | 51.76% | -2.04 [-4.81, +0.74] | 0.2499 | 0.2498 | +0.0001 [-0.0001, +0.0005] |
| Switches and appliances | flip | 54.77% | 56.11% | -1.34 [-5.00, +1.02] | 0.2411 | 0.2420 | -0.0009 [-0.0048, +0.0017] |
| Switches and appliances | platt | 52.87% | 51.94% | +0.93 [-1.30, +3.89] | 0.2446 | 0.2465 | -0.0018 [-0.0042, +0.0004] |

### Change in success gap relative to original RGB

Training alone fixes the deployment reader. Readout alone fixes every retained path. The interaction is the overall shift minus those two contributions. All values are percentage points.

| Task | Reader | Overall [95%] | Training alone [95%] | Readout alone [95%] | Interaction [95%] |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | early | +6.62 [+1.02, +13.38] | +0.09 [-4.07, +3.33] | +0.51 [-3.19, +3.52] | +6.02 [+0.28, +11.62] |
| Cabinets and drawers | flip | +1.62 [-2.31, +6.02] | +1.16 [-2.41, +5.56] | -0.46 [-1.16, +0.09] | +0.93 [+0.28, +1.85] |
| Cabinets and drawers | platt | +3.38 [+0.42, +5.88] | +3.38 [+0.42, +5.88] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Switches and appliances | early | -2.78 [-4.63, -1.11] | -1.94 [-3.70, -0.19] | -0.83 [-2.78, +0.46] | +0.00 [-3.15, +2.78] |
| Switches and appliances | flip | -2.08 [-5.19, +0.46] | -1.16 [-4.07, +1.90] | +0.74 [-0.56, +2.78] | -1.67 [-2.78, -0.56] |
| Switches and appliances | platt | +0.19 [-0.74, +1.11] | +0.19 [-0.74, +1.11] | -0.37 [-1.11, +0.00] | +0.37 [+0.00, +1.11] |

Physical success uses 120 previously measured transitions. The 720 requests per task and seed share five development kitchens. Intervals use all 3,125 paired bootstrap draws of those kitchens, conditional on seeds 17, 29 and 43. They are exploratory and unadjusted for multiple comparisons. Both supervised-start policies inherit outcome labels from their common checkpoint.
