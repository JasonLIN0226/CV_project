# Learned two-view selectors on AI2-THOR

The three matched methods start from the same random weights. The primary comparison uses a frozen RGB reader and mixed feedback.

Each row pairs three seeds and five development kitchens. All selectors deploy greedily. A positive success difference favors our exact DP. Lower Brier is better. [Protocol](protocol.md) · [Per-seed scores and room contrasts](summary.json)

Exact DP, output imitation and REINFORCE share the same starting weights, 360 updates and 3,801,600 candidate sets scored per fit. Imitation uses a full-prefix forecast for supervision. The earlier supervised selector has a different training schedule. All policies use the same recorded physical transitions. The calibrated reader additionally requires reference images.

## Frozen RGB reader, mixed feedback

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 60.28% | — | 0.2916 | 63.7% |
| Cabinets and drawers | Forecast imitation | 60.83% | -0.56 [-1.16, +0.09] | 0.2884 | 62.7% |
| Cabinets and drawers | REINFORCE | 60.37% | -0.09 [-1.30, +0.93] | 0.2885 | 63.4% |
| Cabinets and drawers | Earlier supervised selector | 61.71% | -1.44 [-4.95, +1.34] | 0.2873 | 66.7% |
| Switches and appliances | Exact DP | 52.78% | — | 0.2456 | 35.2% |
| Switches and appliances | Forecast imitation | 52.04% | +0.74 [+0.00, +2.22] | 0.2572 | 35.6% |
| Switches and appliances | REINFORCE | 52.69% | +0.09 [+0.00, +0.28] | 0.2460 | 35.3% |
| Switches and appliances | Earlier supervised selector | 52.13% | +0.65 [-1.11, +3.24] | 0.2473 | 36.4% |

## Frozen RGB reader, final query only

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 59.68% | — | 0.2954 | 63.1% |
| Cabinets and drawers | Forecast imitation | 60.74% | -1.06 [-3.52, +2.41] | 0.2954 | 61.0% |
| Cabinets and drawers | REINFORCE | 59.44% | +0.23 [-0.88, +1.02] | 0.2970 | 63.5% |
| Cabinets and drawers | Earlier supervised selector | 63.66% | -3.98 [-6.81, -1.62] | 0.2833 | 66.7% |
| Switches and appliances | Exact DP | 52.78% | — | 0.2457 | 35.2% |
| Switches and appliances | Forecast imitation | 52.04% | +0.74 [+0.00, +2.22] | 0.2572 | 35.6% |
| Switches and appliances | REINFORCE | 52.69% | +0.09 [+0.00, +0.28] | 0.2457 | 35.1% |
| Switches and appliances | Earlier supervised selector | 51.85% | +0.93 [-0.37, +2.59] | 0.2527 | 36.9% |

## Extra reference images, mixed feedback

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 73.61% | — | 0.1547 | 64.7% |
| Cabinets and drawers | Forecast imitation | 69.72% | +3.89 [-1.76, +10.74] | 0.1630 | 62.5% |
| Cabinets and drawers | REINFORCE | 74.35% | -0.74 [-2.18, +0.46] | 0.1541 | 64.7% |
| Cabinets and drawers | Earlier supervised selector | 75.09% | -1.48 [-8.01, +3.15] | 0.1553 | 66.7% |
| Switches and appliances | Exact DP | 59.26% | — | 0.2282 | 39.4% |
| Switches and appliances | Forecast imitation | 55.23% | +4.03 [-1.48, +9.81] | 0.2365 | 50.7% |
| Switches and appliances | REINFORCE | 59.63% | -0.37 [-3.33, +2.59] | 0.2272 | 38.7% |
| Switches and appliances | Earlier supervised selector | 59.63% | -0.37 [-7.78, +7.04] | 0.2256 | 45.9% |

## Extra reference images, final query only

| Task | Trained selector | Success | DP minus selector, points [95%] | Final Brier | Requested site kept |
|---|---|---:|---:|---:|---:|
| Cabinets and drawers | Exact DP | 73.70% | — | 0.1522 | 62.5% |
| Cabinets and drawers | Forecast imitation | 69.91% | +3.80 [+1.25, +6.90] | 0.1622 | 62.0% |
| Cabinets and drawers | REINFORCE | 73.24% | +0.46 [-0.79, +2.45] | 0.1530 | 63.2% |
| Cabinets and drawers | Earlier supervised selector | 75.09% | -1.39 [-3.94, +1.25] | 0.1556 | 66.7% |
| Switches and appliances | Exact DP | 58.80% | — | 0.2277 | 38.8% |
| Switches and appliances | Forecast imitation | 54.72% | +4.07 [+0.56, +9.81] | 0.2392 | 44.7% |
| Switches and appliances | REINFORCE | 59.91% | -1.11 [-3.33, +0.37] | 0.2259 | 37.9% |
| Switches and appliances | Earlier supervised selector | 59.35% | -0.56 [-4.81, +2.78] | 0.2262 | 38.8% |

Intervals use all 3,125 ordered paired resamples of five rooms and condition on the three fitted seeds. These are exploratory, unadjusted estimates. No held-out confirmation rooms were evaluated.
