# Memory representation results

[Development protocol](representations.md) · [Training and comparison code](../../scripts/train_scorer/room_representation.py)

Success differences are percentage points against encoded eviction. Intervals resample five rooms, paired across the three seeds. Lower Brier is better. One physical transition per room, reset, request and selected command is shared by policies.

| Task | Write rule | Success | Δ success [95%] | Brier | Δ Brier [95%] | State bytes | Fit seconds per seed |
|---|---|---:|---:|---:|---:|---:|---:|
| open | rgb | 60.83% | +0.00 [+0.00, +0.00] | 0.27970 | +0.00000 [+0.00000, +0.00000] | 256 | 2.5 |
| open | encoded | 60.83% | +0.00 [+0.00, +0.00] | 0.27970 | +0.00000 [+0.00000, +0.00000] | 256 | 1.6 |
| open | chunk | 64.68% | +3.84 [+2.59, +5.09] | 0.27726 | -0.00244 [-0.02641, +0.02702] | 256 | 1.9 |
| open | pool | 63.94% | +3.10 [-0.23, +6.44] | 0.29307 | +0.01338 [-0.02217, +0.05617] | 256 | 1.3 |
| open | recurrent | 64.07% | +3.24 [+1.06, +5.32] | 0.27980 | +0.00010 [-0.03672, +0.04616] | 256 | 1.3 |
| open | hybrid | 64.03% | +3.19 [-1.06, +7.87] | 0.31809 | +0.03839 [-0.01088, +0.08956] | 256 | 1.8 |
| open | identifier | 66.57% | +5.74 [+2.55, +8.38] | 0.26373 | -0.01597 [-0.05660, +0.04340] | 15 | 0.7 |
| open | streaming | 66.76% | +5.93 [+2.64, +8.94] | 0.25868 | -0.02102 [-0.06495, +0.04121] | 15 | 0.0 |
| switch | rgb | 53.70% | +0.00 [+0.00, +0.00] | 0.26843 | +0.00000 [+0.00000, +0.00000] | 256 | 2.9 |
| switch | encoded | 53.70% | +0.00 [+0.00, +0.00] | 0.26843 | +0.00000 [+0.00000, +0.00000] | 256 | 1.7 |
| switch | chunk | 53.70% | +0.00 [-2.96, +2.41] | 0.27110 | +0.00267 [-0.01933, +0.02758] | 256 | 2.0 |
| switch | pool | 54.07% | +0.37 [-2.78, +3.15] | 0.28341 | +0.01498 [-0.00962, +0.04203] | 256 | 1.4 |
| switch | recurrent | 58.24% | +4.54 [-1.48, +9.91] | 0.26505 | -0.00338 [-0.02993, +0.02801] | 256 | 1.4 |
| switch | hybrid | 55.93% | +2.22 [-2.22, +5.93] | 0.26845 | +0.00002 [-0.02654, +0.02789] | 256 | 1.9 |
| switch | identifier | 53.70% | -0.00 [-4.44, +5.28] | 0.25285 | -0.01558 [-0.03666, +0.00940] | 15 | 0.9 |
| switch | streaming | 54.35% | +0.65 [-2.41, +5.19] | 0.25472 | -0.01370 [-0.03463, +0.01294] | 15 | 0.0 |

The six main systems use 161,984 dense multiply-accumulates per stream including the first two forced writes. The learned site estimator uses 5,811. All systems share ten RGB site evaluations at 837,920 convolution and linear multiply-accumulates each. Values were cached once per distinct site image. Packing, pooling, nonlinearities and control flow are excluded. The two discrete pixel formats yielded identical training curves and final forecasts for all six fits. The 15-byte fixed map reproduced full-history forecasts within 0.000001.

These are end-to-end memory system comparisons with separately trained heads. The low-resolution RGB arm also stores site, viewpoint and a frozen image score. The comparison does not establish an advantage for full-resolution pixels, learned eviction alone or a new physical benchmark.
