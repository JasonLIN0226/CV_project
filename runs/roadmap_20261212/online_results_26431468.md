# Between-episode adaptation in AI2-THOR

**Joint online minus matched offline destination success was +7.50 [-3.61, +19.44] percentage points.** Intervals use 20,000 paired resamples of five source–destination layout pairs. Three model seeds repeat each sequence. The independent unit is the layout pair. All layouts are development data.

The five 72-visit streams used 574 verified restoration commands, including 293 changes of state. All forecasts preceded action. Identical commands within a visit shared a transition. Fresh walkthroughs use recorded RGB views. The robot executed selected commands live in Unity.

| Policy | Source | Destination | Return | Reward /72 | Brier | Changed commands vs frozen /1080 | Mean update time per stream (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 85.0% | 68.3% | 84.4% | 57.07 | 0.1528 | 0 | 0.00 |
| Online selector | 73.9% | 75.8% | 67.8% | 52.20 | 0.1577 | 265 | 0.65 |
| Online world model | 85.0% | 67.2% | 83.6% | 56.60 | 0.1532 | 7 | 0.33 |
| Online joint | 74.2% | 74.4% | 67.5% | 51.87 | 0.1585 | 264 | 0.60 |
| Offline selector | 74.2% | 68.1% | 72.2% | 51.47 | 0.1716 | 194 | 0.47 |
| Offline world model | 85.0% | 68.3% | 84.4% | 57.07 | 0.1498 | 0 | 0.28 |
| Offline joint | 75.6% | 66.9% | 73.9% | 51.93 | 0.1620 | 191 | 0.47 |
| 15-byte summary | 97.2% | 70.8% | 97.2% | 63.67 | 0.1094 | 171 | 0.00 |
| Recent | 50.0% | 57.5% | 42.5% | 36.00 | 0.2500 | 388 | 0.00 |

## Paired change in restoration success, percentage points [95%]

| Online rule | Reference | Destination | All visits |
|---|---|---:|---:|
| Online selector | Frozen | +7.50 [+0.56, +14.72] | -6.76 [-9.26, -3.80] |
| Online selector | Offline selector | +7.78 [+0.28, +17.78] | +1.02 [-1.85, +3.61] |
| Online world model | Frozen | -1.11 [-3.33, +0.00] | -0.65 [-1.48, -0.09] |
| Online world model | Offline world model | -1.11 [-3.33, +0.00] | -0.65 [-1.48, -0.09] |
| Online joint | Frozen | +6.11 [-1.94, +13.89] | -7.22 [-9.26, -5.09] |
| Online joint | Offline joint | +7.50 [-3.61, +19.44] | -0.09 [-2.41, +1.94] |

## Adaptation across the three phases

Each block contains eight visits. Recovery counts indicate the first destination block to reach the last source block’s success, across 15 stream–seed combinations. The last count is right-censored. Return change compares the first return block to the last source block. This is a descriptive forgetting check.

| Policy | Source blocks (%) | Destination blocks (%) | Return blocks (%) | Destination pp / visit | Recovery by 8, 16, 24, censored | Return change, pp |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 85.0, 83.3, 86.7 | 64.2, 68.3, 72.5 | 86.7, 80.0, 86.7 | +0.52 | 3, 2, 0, 10 | +0.00 [-5.83, +7.50] |
| Online selector | 82.5, 75.8, 63.3 | 71.7, 74.2, 81.7 | 70.8, 60.8, 71.7 | +0.62 | 13, 1, 0, 1 | +7.50 [-6.67, +29.17] |
| Online world model | 85.0, 83.3, 86.7 | 64.2, 67.5, 70.0 | 86.7, 78.3, 85.8 | +0.36 | 3, 2, 0, 10 | +0.00 [-5.83, +7.50] |
| Online joint | 82.5, 75.8, 64.2 | 70.8, 73.3, 79.2 | 71.7, 62.5, 68.3 | +0.52 | 12, 1, 1, 1 | +7.50 [-5.00, +29.17] |
| Offline selector | 73.3, 75.8, 73.3 | 60.8, 74.2, 69.2 | 75.0, 65.0, 76.7 | +0.52 | 5, 4, 1, 5 | +1.67 [-10.83, +14.17] |
| Offline world model | 85.0, 83.3, 86.7 | 64.2, 68.3, 72.5 | 86.7, 80.0, 86.7 | +0.52 | 3, 2, 0, 10 | +0.00 [-5.83, +7.50] |
| Offline joint | 75.0, 78.3, 73.3 | 59.2, 74.2, 67.5 | 78.3, 65.8, 77.5 | +0.52 | 4, 3, 2, 6 | +5.00 [-5.83, +15.83] |
| 15-byte summary | 95.8, 99.2, 96.7 | 60.8, 72.5, 79.2 | 96.7, 98.3, 96.7 | +1.15 | 3, 2, 3, 7 | +0.00 [-2.50, +2.50] |
| Recent | 57.5, 42.5, 50.0 | 57.5, 57.5, 57.5 | 45.0, 42.5, 40.0 | +0.00 | 12, 0, 3, 0 | -5.00 [-22.50, +22.50] |

Every adaptive arm and its corresponding offline control used 72 updates over 548 episode examples per seed and stream. Online updates occurred only after acting. The separate replay buffer held at most eight trajectories. The source layout was seen during pretraining. The destination simultaneously changed layout and late-request probabilities.

[Protocol](online_protocol.md) · [Estimates, seeds and timing](online_results_26431468.json)
