# Reader calibration and direct policy optimization

**Privileged calibration** uses a reference image from every pose in a known all-zero fixture state. Selector inputs remain the original RGB features throughout. Repricing changes only the reader that supplies the training losses. All controls reproduced the original archived pairs and scores within the protocol tolerance.

This exploratory comparison replays physical outcomes recorded in five previously examined AI2-THOR development rooms. No new simulator sessions. [Protocol](protocol.md) · [All results](summary.json)

## Cabinets and drawers

| Selector | Training prices | Readout | Early Brier | Final Brier | Mixed | Success | Site kept |
|---|---|---|---:|---:|---:|---:|---:|
| Fresh, mixed | RGB | RGB | 0.2842 | 0.2916 | 0.2879 | 60.3% | 63.7% |
| Fresh, mixed | RGB | Calibrated | 0.1223 | 0.1609 | 0.1416 | 72.0% | 63.7% |
| Fresh, mixed | Calibrated | RGB | 0.2820 | 0.2885 | 0.2853 | 59.9% | 64.7% |
| Fresh, mixed | Calibrated | Calibrated | 0.1239 | 0.1547 | 0.1393 | 73.6% | 64.7% |
| Fresh, final | RGB | RGB | 0.2844 | 0.2954 | 0.2899 | 59.7% | 63.1% |
| Fresh, final | RGB | Calibrated | 0.1278 | 0.1610 | 0.1444 | 71.6% | 63.1% |
| Fresh, final | Calibrated | RGB | 0.2797 | 0.2816 | 0.2807 | 60.0% | 62.5% |
| Fresh, final | Calibrated | Calibrated | 0.1282 | 0.1522 | 0.1402 | 73.7% | 62.5% |
| Supervised start, mixed | RGB | RGB | 0.2976 | 0.3161 | 0.3068 | 58.5% | 66.7% |
| Supervised start, mixed | RGB | Calibrated | 0.1238 | 0.1596 | 0.1417 | 71.9% | 66.7% |
| Supervised start, mixed | Calibrated | RGB | 0.2929 | 0.2983 | 0.2956 | 59.4% | 66.7% |
| Supervised start, mixed | Calibrated | Calibrated | 0.1264 | 0.1601 | 0.1433 | 72.0% | 66.7% |
| Supervised start, final | RGB | RGB | 0.2961 | 0.3124 | 0.3042 | 58.8% | 66.7% |
| Supervised start, final | RGB | Calibrated | 0.1250 | 0.1533 | 0.1391 | 72.6% | 66.7% |
| Supervised start, final | Calibrated | RGB | 0.2704 | 0.2691 | 0.2697 | 63.3% | 66.7% |
| Supervised start, final | Calibrated | Calibrated | 0.1314 | 0.1486 | 0.1400 | 74.9% | 66.7% |
| Coverage + confidence | — | RGB | 0.2831 | 0.2786 | 0.2809 | 62.0% | 66.7% |
| Coverage + confidence | — | Calibrated | 0.1321 | 0.1602 | 0.1461 | 71.5% | 66.7% |
| Original final | RGB | RGB | 0.2823 | 0.2833 | 0.2828 | 63.7% | 66.7% |
| Original final | RGB | Calibrated | 0.1303 | 0.1611 | 0.1457 | 74.3% | 66.7% |
| Original mixed | RGB | RGB | 0.2857 | 0.2873 | 0.2865 | 61.7% | 66.7% |
| Original mixed | RGB | Calibrated | 0.1262 | 0.1557 | 0.1409 | 73.8% | 66.7% |

| DP arm | Intervention | Final Brier [95%] | Success in points [95%] | Site kept in points [95%] |
|---|---|---:|---:|---:|
| Fresh, mixed | Calibrated minus RGB prices, calibrated readout | -0.0062 [-0.0155, +0.0014] | +1.6 [-0.5, +3.7] | +1.0 [-0.6, +2.6] |
| Fresh, mixed | Calibrated minus RGB readout, RGB prices | -0.1308 [-0.1757, -0.0858] | +11.8 [+3.0, +20.6] | +0.0 [+0.0, +0.0] |
| Fresh, mixed | Repriced minus coverage, calibrated readout | -0.0055 [-0.0256, +0.0117] | +2.1 [-1.2, +6.1] | -2.0 [-3.2, -0.8] |
| Fresh, final | Calibrated minus RGB prices, calibrated readout | -0.0088 [-0.0231, +0.0012] | +2.1 [+0.2, +4.2] | -0.6 [-2.0, +1.1] |
| Fresh, final | Calibrated minus RGB readout, RGB prices | -0.1345 [-0.1767, -0.0993] | +11.9 [+4.6, +19.3] | +0.0 [+0.0, +0.0] |
| Fresh, final | Repriced minus coverage, calibrated readout | -0.0079 [-0.0234, +0.0070] | +2.2 [-0.2, +5.6] | -4.2 [-5.1, -3.0] |
| Supervised start, mixed | Calibrated minus RGB prices, calibrated readout | +0.0005 [-0.0104, +0.0096] | +0.2 [-1.7, +2.1] | +0.0 [+0.0, +0.0] |
| Supervised start, mixed | Calibrated minus RGB readout, RGB prices | -0.1565 [-0.2103, -0.1027] | +13.3 [+3.5, +23.1] | +0.0 [+0.0, +0.0] |
| Supervised start, mixed | Repriced minus coverage, calibrated readout | -0.0001 [-0.0088, +0.0088] | +0.5 [-1.7, +2.8] | +0.0 [+0.0, +0.0] |
| Supervised start, final | Calibrated minus RGB prices, calibrated readout | -0.0047 [-0.0267, +0.0141] | +2.2 [-0.5, +5.9] | +0.0 [+0.0, +0.0] |
| Supervised start, final | Calibrated minus RGB readout, RGB prices | -0.1591 [-0.2271, -0.0911] | +13.9 [+2.8, +25.0] | +0.0 [+0.0, +0.0] |
| Supervised start, final | Repriced minus coverage, calibrated readout | -0.0115 [-0.0317, +0.0002] | +3.3 [+0.4, +6.9] | +0.0 [+0.0, +0.0] |

## Switches and appliances

| Selector | Training prices | Readout | Early Brier | Final Brier | Mixed | Success | Site kept |
|---|---|---|---:|---:|---:|---:|---:|
| Fresh, mixed | RGB | RGB | 0.2549 | 0.2456 | 0.2502 | 52.8% | 35.2% |
| Fresh, mixed | RGB | Calibrated | 0.2257 | 0.2299 | 0.2278 | 58.5% | 35.2% |
| Fresh, mixed | Calibrated | RGB | 0.2552 | 0.2494 | 0.2523 | 52.8% | 39.4% |
| Fresh, mixed | Calibrated | Calibrated | 0.2252 | 0.2282 | 0.2267 | 59.3% | 39.4% |
| Fresh, final | RGB | RGB | 0.2550 | 0.2457 | 0.2504 | 52.8% | 35.2% |
| Fresh, final | RGB | Calibrated | 0.2257 | 0.2297 | 0.2277 | 58.7% | 35.2% |
| Fresh, final | Calibrated | RGB | 0.2559 | 0.2503 | 0.2531 | 51.6% | 38.8% |
| Fresh, final | Calibrated | Calibrated | 0.2251 | 0.2277 | 0.2264 | 58.8% | 38.8% |
| Supervised start, mixed | RGB | RGB | 0.2557 | 0.2491 | 0.2524 | 52.6% | 42.1% |
| Supervised start, mixed | RGB | Calibrated | 0.2254 | 0.2288 | 0.2271 | 59.3% | 42.1% |
| Supervised start, mixed | Calibrated | RGB | 0.2544 | 0.2479 | 0.2511 | 52.5% | 41.9% |
| Supervised start, mixed | Calibrated | Calibrated | 0.2243 | 0.2261 | 0.2252 | 59.8% | 41.9% |
| Supervised start, final | RGB | RGB | 0.2563 | 0.2496 | 0.2529 | 52.8% | 39.6% |
| Supervised start, final | RGB | Calibrated | 0.2249 | 0.2283 | 0.2266 | 59.8% | 39.6% |
| Supervised start, final | Calibrated | RGB | 0.2544 | 0.2474 | 0.2509 | 53.1% | 40.5% |
| Supervised start, final | Calibrated | Calibrated | 0.2240 | 0.2247 | 0.2244 | 61.5% | 40.5% |
| Coverage + confidence | — | RGB | 0.2576 | 0.2570 | 0.2573 | 53.7% | 66.7% |
| Coverage + confidence | — | Calibrated | 0.2241 | 0.2244 | 0.2243 | 62.0% | 66.7% |
| Original final | RGB | RGB | 0.2569 | 0.2527 | 0.2548 | 51.9% | 36.9% |
| Original final | RGB | Calibrated | 0.2260 | 0.2298 | 0.2279 | 57.6% | 36.9% |
| Original mixed | RGB | RGB | 0.2559 | 0.2473 | 0.2516 | 52.1% | 36.4% |
| Original mixed | RGB | Calibrated | 0.2255 | 0.2297 | 0.2276 | 58.1% | 36.4% |

| DP arm | Intervention | Final Brier [95%] | Success in points [95%] | Site kept in points [95%] |
|---|---|---:|---:|---:|
| Fresh, mixed | Calibrated minus RGB prices, calibrated readout | -0.0017 [-0.0145, +0.0131] | +0.7 [-5.7, +6.5] | +4.3 [+0.2, +8.0] |
| Fresh, mixed | Calibrated minus RGB readout, RGB prices | -0.0157 [-0.0298, -0.0055] | +5.7 [+1.9, +9.6] | +0.0 [+0.0, +0.0] |
| Fresh, mixed | Repriced minus coverage, calibrated readout | +0.0038 [-0.0012, +0.0108] | -2.8 [-7.6, +0.7] | -27.2 [-30.9, -23.9] |
| Fresh, final | Calibrated minus RGB prices, calibrated readout | -0.0021 [-0.0107, +0.0076] | +0.1 [-5.6, +4.7] | +3.6 [-0.1, +8.1] |
| Fresh, final | Calibrated minus RGB readout, RGB prices | -0.0160 [-0.0298, -0.0056] | +5.9 [+1.9, +10.0] | +0.0 [+0.0, +0.0] |
| Fresh, final | Repriced minus coverage, calibrated readout | +0.0033 [+0.0003, +0.0063] | -3.2 [-6.4, -0.8] | -27.9 [-31.4, -24.4] |
| Supervised start, mixed | Calibrated minus RGB prices, calibrated readout | -0.0027 [-0.0062, +0.0008] | +0.6 [-2.6, +3.7] | -0.2 [-5.0, +4.8] |
| Supervised start, mixed | Calibrated minus RGB readout, RGB prices | -0.0204 [-0.0362, -0.0056] | +6.7 [+2.8, +10.4] | +0.0 [+0.0, +0.0] |
| Supervised start, mixed | Repriced minus coverage, calibrated readout | +0.0017 [-0.0020, +0.0057] | -2.2 [-4.0, -0.8] | -24.7 [-28.3, -21.1] |
| Supervised start, final | Calibrated minus RGB prices, calibrated readout | -0.0035 [-0.0080, -0.0005] | +1.7 [-0.7, +4.3] | +0.8 [-2.1, +3.5] |
| Supervised start, final | Calibrated minus RGB readout, RGB prices | -0.0213 [-0.0372, -0.0068] | +7.0 [+3.1, +10.4] | +0.0 [+0.0, +0.0] |
| Supervised start, final | Repriced minus coverage, calibrated readout | +0.0003 [-0.0038, +0.0049] | -0.6 [-2.0, +0.7] | -26.2 [-29.3, -23.1] |

Intervals use all 3,125 ordered room bootstrap samples with all seeds and episodes paired. The primary contrast is the first row of each paired table. Lower Brier is better.
