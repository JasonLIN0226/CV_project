# Paired PushT forecasts and compute

[Plan](protocol.md) · [Forecast identity](diagnostic.md) · [Crossed slots](slots.md) · [Reproduction](reproduction.md)

O trains on observed features. I trains on full-prefix forecasts. Both use the same sampled policy-gradient algorithm. Lower MSE is better. Positive O − I favors imitation. Four paths use CPU and 16 paths use H200. Compare targets within each row. The primary test uses 16 paths from the supervised start at +192.

| Start · paths | Additional steps | Score | O | I | O − I [95%] |
|---|---:|---|---:|---:|---:|
| Supervised · 16 | 192 | Final | 0.48777 | 0.47074 | +0.01703 [+0.00204, +0.03164] |
| Supervised · 16 | 64 | Final | 0.48762 | 0.46896 | +0.01866 [+0.00415, +0.03336] |
| Supervised · 16 | 0 | Final | 0.49074 | 0.46991 | +0.02084 [+0.00501, +0.03717] |
| Supervised · 16 | 0 | Mixed | 0.66033 | 0.65412 | +0.00621 [-0.00176, +0.01396] |
| Random · 16 | 192 | Final | 0.50197 | 0.52275 | -0.02078 [-0.04254, -0.00057] |
| Random · 16 | 64 | Final | 0.49802 | 0.50325 | -0.00523 [-0.01948, +0.00829] |
| Random · 16 | 0 | Final | 0.49916 | 0.49782 | +0.00134 [-0.01055, +0.01365] |
| Random · 16 | 0 | Mixed | 0.66329 | 0.66471 | -0.00142 [-0.00789, +0.00515] |
| Supervised · 4 | 192 | Final | 0.47801 | 0.48340 | -0.00539 [-0.02163, +0.01103] |
| Supervised · 4 | 64 | Final | 0.47429 | 0.47890 | -0.00461 [-0.02140, +0.01266] |
| Supervised · 4 | 0 | Final | 0.47470 | 0.47976 | -0.00506 [-0.01979, +0.01021] |
| Supervised · 4 | 0 | Mixed | 0.65103 | 0.65859 | -0.00756 [-0.01558, +0.00080] |
| Random · 4 | 192 | Final | 0.50609 | 0.51031 | -0.00422 [-0.02330, +0.01598] |
| Random · 4 | 64 | Final | 0.50003 | 0.49911 | +0.00092 [-0.01698, +0.01876] |
| Random · 4 | 0 | Final | 0.50338 | 0.49177 | +0.01161 [-0.00376, +0.02729] |
| Random · 4 | 0 | Mixed | 0.66582 | 0.66016 | +0.00565 [-0.00199, +0.01371] |

## What survives the 192 changing images?

Marker labels are used here only for diagnosis. Both hit means both retain at least one frame of the three-frame display. A pair match requires identical frame indices in both slots. All quantities are percentages. The last column is a difference in percentage points.

| Start · paths | O hit | I hit | Both hit | Both miss | Same pair | O hit − I hit [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Supervised · 16 | 97.2 | 96.5 | 94.4 | 0.7 | 8.3 | 0.7 [-1.7, 3.1] |
| Random · 16 | 93.1 | 79.5 | 75.7 | 3.1 | 26.0 | 13.5 [6.2, 21.2] |
| Supervised · 4 | 97.2 | 96.9 | 95.1 | 1.0 | 6.6 | 0.3 [-2.1, 2.8] |
| Random · 4 | 89.9 | 87.5 | 79.5 | 2.1 | 20.8 | 2.4 [-4.5, 9.4] |

## Why can the objectives rank pairs differently?

Let F be the full-prefix forecast and Y the actual future. O and I here denote the two deployed forecasts. The observed gap equals the difference in squared distances to F plus twice the mean of (O − I)(F − Y). The identity was checked for every episode and horizon. Reversal means that the two criteria favor opposite pairs. The percentage in the final column excludes ties within 0.000001 on either criterion. The denominator counts seed and episode combinations. One realized future per history cannot establish that F differs from a conditional mean.

| Start · paths | Distance gap to F [95%] | Residual term [95%] | Reversal % of all | Strict comparisons | Reversal % among strict [95%] |
|---|---:|---:|---:|---:|---:|
| Supervised · 16 | +0.00838 [+0.00242, +0.01464] | +0.00865 [-0.00657, +0.02293] | 34.0 | 264 | 37.1 [31.3, 43.3] |
| Random · 16 | -0.00853 [-0.02761, +0.00880] | -0.01225 [-0.02768, +0.00232] | 26.0 | 213 | 35.2 [28.6, 42.0] |
| Supervised · 4 | +0.00919 [+0.00126, +0.01744] | -0.01458 [-0.03250, +0.00268] | 34.4 | 269 | 36.8 [30.7, 42.9] |
| Random · 4 | +0.00181 [-0.01718, +0.02134] | -0.00603 [-0.02101, +0.00735] | 22.6 | 228 | 28.5 [24.0, 33.2] |

| Start · paths | Full-prefix MSE at +192 | O minus full [95%] | I minus full [95%] |
|---|---:|---:|---:|
| Supervised · 16 | 0.48651 | +0.00126 [-0.02440, +0.02672] | -0.01578 [-0.03986, +0.00871] |
| Random · 16 | 0.48651 | +0.01546 [-0.01214, +0.04429] | +0.03623 [+0.00131, +0.07500] |
| Supervised · 4 | 0.48651 | -0.00850 [-0.03590, +0.01887] | -0.00311 [-0.02633, +0.02073] |
| Random · 4 | 0.48651 | +0.01957 [-0.01037, +0.05180] | +0.02379 [-0.00638, +0.05648] |

## Cross the two slots

Keep cases where each policy stores one marked frame and one other frame. Use all four combinations in the same world model, with chronological sorting and the correct actions and ages. The two MSE contributions split the interaction evenly and sum to the gap on this subset. Switching one record requires retrospective access. These are conditional diagnostics.

| Start · paths | Eligible / 288 | Same marker % [95%] | Same other frame % [95%] | Marker contribution [95%] | Other contribution [95%] |
|---|---:|---:|---:|---:|---:|
| Supervised · 16 | 266 | 65.4 [57.8, 73.1] | 12.0 [6.3, 18.6] | +0.01546 [+0.00048, +0.03053] | +0.00314 [+0.00070, +0.00565] |
| Random · 16 | 46 | 76.1 [56.8, 90.6] | 26.1 [5.6, 47.5] | +0.00039 [-0.02461, +0.02407] | +0.00290 [-0.00458, +0.01061] |
| Supervised · 4 | 260 | 71.2 [62.8, 79.0] | 10.4 [5.4, 15.9] | -0.00281 [-0.01939, +0.01395] | +0.00053 [-0.00425, +0.00487] |
| Random · 4 | 58 | 60.3 [40.5, 75.0] | 36.2 [13.9, 58.0] | +0.01337 [-0.01361, +0.04815] | +0.00194 [-0.01161, +0.01788] |

## Training work per fit

Each fitted selector uses 1,350 updates. Visits and the number of recent-context forecasts match exactly. Identical memories within a minibatch share one forecast. The adapter counts below reflect the resulting number of memory-dependent evaluations. Timing covers optimization only. I additionally caches 138,393 full-prefix forecasts and checks 36 two-slot forecasts per fit. Full-prefix setup seconds include these checks. O uses the archived observed projections. Time excludes shared preprocessing, world model training, warm starts, evaluation and job setup. The runs were separate. CPU contention can differ.

| Start · paths | Seed pair | Visits | O / I adapter rows | O / I fit seconds | Full setup seconds | O / I final MSE at +192 |
|---|---|---:|---:|---:|---:|---:|
| Supervised · 16 | 17, 113 | 66,428,640 | 12,456,699 / 11,428,540 | 84.4 / 82.4 | 0.4 | 0.47728 / 0.46761 |
| Supervised · 16 | 29, 127 | 66,428,640 | 14,339,427 / 13,273,911 | 84.1 / 82.4 | 0.4 | 0.49664 / 0.48164 |
| Supervised · 16 | 43, 149 | 66,428,640 | 14,467,079 / 12,436,071 | 84.7 / 83.5 | 0.5 | 0.48938 / 0.46295 |
| Random · 16 | 17, 113 | 66,428,640 | 6,231,551 / 5,444,171 | 82.8 / 82.3 | 0.4 | 0.50745 / 0.55900 |
| Random · 16 | 29, 127 | 66,428,640 | 6,155,446 / 5,321,289 | 79.4 / 81.7 | 0.5 | 0.50062 / 0.50109 |
| Random · 16 | 43, 149 | 66,428,640 | 5,940,927 / 5,390,365 | 78.5 / 83.0 | 0.4 | 0.49784 / 0.50815 |
| Supervised · 4 | 17, 113 | 16,607,160 | 8,822,278 / 8,543,752 | 1167.0 / 1364.8 | 24.9 | 0.46529 / 0.47491 |
| Supervised · 4 | 29, 127 | 16,607,160 | 9,548,640 / 9,087,253 | 1178.3 / 1364.7 | 24.6 | 0.48730 / 0.49629 |
| Supervised · 4 | 43, 149 | 16,607,160 | 9,581,229 / 8,858,053 | 1196.1 / 1374.1 | 25.3 | 0.48144 / 0.47900 |
| Random · 4 | 17, 113 | 16,607,160 | 5,123,402 / 4,734,842 | 1096.8 / 1273.4 | 31.2 | 0.50196 / 0.51007 |
| Random · 4 | 29, 127 | 16,607,160 | 5,267,133 / 4,781,426 | 1090.7 / 1271.4 | 31.9 | 0.51172 / 0.52122 |
| Random · 4 | 43, 149 | 16,607,160 | 4,954,938 / 4,785,561 | 1091.7 / 1257.3 | 32.4 | 0.50457 / 0.49962 |

The recent-context model processes 4,151,790 rows per fit. A full reusable two-slot loss table would have 60,455,316 pair rows. Each target is compared on the same 32 families of three siblings, using three fixed fitted seed pairs. Bootstrap intervals use 20,000 family draws with seed 65433, preserving all pairings. Ratios recompute both counts for each draw. No multiplicity correction. The 288 seed and episode combinations share 32 independent families.

## Input and replay evidence

- Supervised · 16 · [replay](mixed16_results.json) · [slot checks](mixed16_slots.json) · [fit 17](mixed16_17.json) · [fit 29](mixed16_29.json) · [fit 43](mixed16_43.json). Largest native forecast MSE discrepancy 1.4e-06.
- Random · 16 · [replay](cold16_results.json) · [slot checks](cold16_slots.json) · [fit 17](cold16_17.json) · [fit 29](cold16_29.json) · [fit 43](cold16_43.json). Largest native forecast MSE discrepancy 1.6e-06.
- Supervised · 4 · [replay](warm4_results.json) · [slot checks](warm4_slots.json) · [fit 17](warm4_17.json) · [fit 29](warm4_29.json) · [fit 43](warm4_43.json). Largest native forecast MSE discrepancy 1.3e-06.
- Random · 4 · [replay](cold4_results.json) · [slot checks](cold4_slots.json) · [fit 17](cold4_17.json) · [fit 29](cold4_29.json) · [fit 43](cold4_43.json). Largest native forecast MSE discrepancy 1.2e-06.
