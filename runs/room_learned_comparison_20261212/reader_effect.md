# Does the reader change which training method wins?

Exploratory follow-up motivated by the supervised-start cabinet result. Entries are differences in restoration success in percentage points. The last column measures the change in the exact DP advantage when both training costs and evaluation use the reader with extra reference images. It subtracts the RGB difference within each room before resampling. All selectors receive the same RGB inputs.

[Random starts](README.md) · [Supervised starts](warm/README.md) · [Details](reader_effect.json)

| Start | Task | Feedback | Exact DP minus | RGB [95%] | Calibrated [95%] | Change [95%] |
|---|---|---|---|---:|---:|---:|
| fresh | Cabinets and drawers | Mixed | Imitation | -0.56 [-1.16, +0.09] | +3.89 [-1.76, +10.74] | +4.44 [-0.83, +11.57] |
| fresh | Cabinets and drawers | Mixed | REINFORCE | -0.09 [-1.30, +0.93] | -0.74 [-2.18, +0.46] | -0.65 [-2.18, +0.88] |
| fresh | Cabinets and drawers | Final | Imitation | -1.06 [-3.52, +2.41] | +3.80 [+1.25, +6.90] | +4.86 [+1.02, +9.40] |
| fresh | Cabinets and drawers | Final | REINFORCE | +0.23 [-0.88, +1.02] | +0.46 [-0.79, +2.45] | +0.23 [-1.39, +2.22] |
| fresh | Switches and appliances | Mixed | Imitation | +0.74 [+0.00, +2.22] | +4.03 [-1.48, +9.81] | +3.29 [-1.85, +9.31] |
| fresh | Switches and appliances | Mixed | REINFORCE | +0.09 [+0.00, +0.28] | -0.37 [-3.33, +2.59] | -0.46 [-3.33, +2.50] |
| fresh | Switches and appliances | Final | Imitation | +0.74 [+0.00, +2.22] | +4.07 [+0.56, +9.81] | +3.33 [-0.28, +9.35] |
| fresh | Switches and appliances | Final | REINFORCE | +0.09 [+0.00, +0.28] | -1.11 [-3.33, +0.37] | -1.20 [-3.52, +0.37] |
| warm | Cabinets and drawers | Mixed | Imitation | -0.93 [-3.19, +1.39] | +1.62 [-1.99, +5.23] | +2.55 [-2.87, +7.96] |
| warm | Cabinets and drawers | Mixed | REINFORCE | -0.05 [-2.08, +1.99] | +0.79 [-0.56, +2.22] | +0.83 [-1.67, +3.33] |
| warm | Cabinets and drawers | Final | Imitation | -4.17 [-6.81, -1.67] | +4.54 [+0.65, +8.43] | +8.70 [+3.47, +13.75] |
| warm | Cabinets and drawers | Final | REINFORCE | +0.37 [-1.16, +1.85] | -0.19 [-0.51, +0.19] | -0.56 [-1.94, +0.88] |
| warm | Switches and appliances | Mixed | Imitation | +0.56 [-0.74, +2.22] | -0.00 [-2.22, +2.22] | -0.56 [-3.89, +2.78] |
| warm | Switches and appliances | Mixed | REINFORCE | -0.28 [-0.83, +0.00] | +0.09 [-0.93, +1.11] | +0.37 [-0.93, +1.94] |
| warm | Switches and appliances | Final | Imitation | +0.74 [-0.56, +2.78] | +3.89 [+2.41, +6.11] | +3.15 [+0.56, +6.48] |
| warm | Switches and appliances | Final | REINFORCE | -0.46 [-1.67, +0.28] | +0.93 [+0.00, +2.41] | +1.39 [-0.19, +3.98] |

Percentile intervals retain the same five development kitchens, three fitted seeds and every request. Intervals are unadjusted for multiple checks. The change includes the effect of calibration on both training and evaluation. It cannot distinguish the two mechanisms.
