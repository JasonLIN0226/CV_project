# Learned two-view selectors on AI2-THOR with a supervised start

The three continued training arms start from the same supervised RGB checkpoint for each task, seed and feedback schedule. All inherit outcome supervision. The earlier calibrated supervised reference was separately trained on calibrated costs.

Each row pairs three seeds and five development kitchens. All selectors deploy greedily. A positive success difference favors our exact DP. Lower Brier is better. [Protocol](../protocol.md) · [Per-seed scores and room contrasts](summary.json)

Exact DP, output imitation and REINFORCE share the same starting weights, 360 updates and 3,801,600 candidate sets scored per fit. Imitation uses a full-prefix forecast for supervision. The earlier supervised selector has a different training schedule. All policies use the same recorded physical transitions. The calibrated reader additionally requires reference images.

## Frozen RGB reader, mixed feedback

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 58.52% | — | 0.3161 | 66.7% |
| Cabinets and drawers | Forecast imitation | 59.44% | -0.93 [-3.19, +1.39] | 0.3193 | 66.4% |
| Cabinets and drawers | REINFORCE | 58.56% | -0.05 [-2.08, +1.99] | 0.3166 | 66.7% |
| Cabinets and drawers | Earlier supervised selector | 61.71% | -3.19 [-4.72, -1.81] | 0.2873 | 66.7% |
| Switches and appliances | Exact DP | 52.59% | — | 0.2491 | 42.1% |
| Switches and appliances | Forecast imitation | 52.04% | +0.56 [-0.74, +2.22] | 0.2552 | 42.7% |
| Switches and appliances | REINFORCE | 52.87% | -0.28 [-0.83, +0.00] | 0.2487 | 42.1% |
| Switches and appliances | Earlier supervised selector | 52.13% | +0.46 [-0.56, +2.13] | 0.2473 | 36.4% |

## Frozen RGB reader, final query only

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 58.75% | — | 0.3124 | 66.7% |
| Cabinets and drawers | Forecast imitation | 62.92% | -4.17 [-6.81, -1.67] | 0.2938 | 66.5% |
| Cabinets and drawers | REINFORCE | 58.38% | +0.37 [-1.16, +1.85] | 0.3095 | 66.7% |
| Cabinets and drawers | Earlier supervised selector | 63.66% | -4.91 [-6.57, -3.66] | 0.2833 | 66.7% |
| Switches and appliances | Exact DP | 52.78% | — | 0.2496 | 39.6% |
| Switches and appliances | Forecast imitation | 52.04% | +0.74 [-0.56, +2.78] | 0.2544 | 39.9% |
| Switches and appliances | REINFORCE | 53.24% | -0.46 [-1.67, +0.28] | 0.2494 | 40.4% |
| Switches and appliances | Earlier supervised selector | 51.85% | +0.93 [+0.00, +2.41] | 0.2527 | 36.9% |

## Extra reference images, mixed feedback

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 72.04% | — | 0.1601 | 66.7% |
| Cabinets and drawers | Forecast imitation | 70.42% | +1.62 [-1.99, +5.23] | 0.1609 | 66.4% |
| Cabinets and drawers | REINFORCE | 71.25% | +0.79 [-0.56, +2.22] | 0.1621 | 66.7% |
| Cabinets and drawers | Earlier supervised selector | 75.09% | -3.06 [-9.81, +1.25] | 0.1553 | 66.7% |
| Switches and appliances | Exact DP | 59.81% | — | 0.2261 | 41.9% |
| Switches and appliances | Forecast imitation | 59.81% | -0.00 [-2.22, +2.22] | 0.2275 | 64.2% |
| Switches and appliances | REINFORCE | 59.72% | +0.09 [-0.93, +1.11] | 0.2265 | 42.2% |
| Switches and appliances | Earlier supervised selector | 59.63% | +0.19 [-1.30, +2.50] | 0.2256 | 45.9% |

## Extra reference images, final query only

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 74.86% | — | 0.1486 | 66.7% |
| Cabinets and drawers | Forecast imitation | 70.32% | +4.54 [+0.65, +8.43] | 0.1625 | 66.1% |
| Cabinets and drawers | REINFORCE | 75.05% | -0.19 [-0.51, +0.19] | 0.1463 | 66.6% |
| Cabinets and drawers | Earlier supervised selector | 75.09% | -0.23 [-3.29, +2.82] | 0.1556 | 66.7% |
| Switches and appliances | Exact DP | 61.48% | — | 0.2247 | 40.5% |
| Switches and appliances | Forecast imitation | 57.59% | +3.89 [+2.41, +6.11] | 0.2318 | 58.0% |
| Switches and appliances | REINFORCE | 60.56% | +0.93 [+0.00, +2.41] | 0.2254 | 38.2% |
| Switches and appliances | Earlier supervised selector | 59.35% | +2.13 [+0.74, +3.61] | 0.2262 | 38.8% |

Intervals use all 3,125 ordered paired resamples of five rooms and condition on the three fitted seeds. These are exploratory, unadjusted estimates. No held-out confirmation rooms were evaluated.
