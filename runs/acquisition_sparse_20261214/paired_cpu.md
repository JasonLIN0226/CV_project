# How much does initialization matter for sparse RL?

[Plan](paired_cpu_plan.md) · [Longer holds](hold_replay.md) · [Paired family scores](paired_cpu.json)

The two CPU fits use four sampled paths, matched random draws, 30 epochs and the same 1,350 updates. The supervised start inherits a dense preprocessing and training cost. All checkpoints use greedy deployment. The two archived supervision controls trained on H200.

## Clean

| Policy | Native mixed MSE | Final MSE, native / +64 / +192 | Marker retained %, same order |
|---|---:|---:|---:|
| Random start | 0.67848 | 0.50595 / 0.50695 / 0.51122 | 92.0 / 92.0 / 92.0 |
| Supervised start | 0.63793 | 0.47521 / 0.47413 / 0.47493 | 94.4 / 94.4 / 94.4 |
| Supervised checkpoint | 0.65445 | 0.47297 / 0.47396 / 0.48073 | 84.7 / 85.8 / 85.8 |
| Continued supervision | 0.66007 | 0.47742 / 0.47834 / 0.48421 | 82.3 / 81.9 / 81.6 |

| Supervised-start RL minus | Mixed MSE [95%] | Final MSE at +192 [95%] |
|---|---:|---:|
| Random start | -0.04055 [-0.05112, -0.02965] | -0.03628 [-0.05635, -0.01675] |
| Supervised checkpoint | -0.01653 [-0.02464, -0.00885] | -0.00580 [-0.01732, +0.00593] |
| Continued supervision | -0.02214 [-0.03427, -0.01163] | -0.00927 [-0.02135, +0.00252] |

Supervised-start sparse continuation evaluated 9,233,928 memory forecasts on average, or 15.3% of one table. The starting selector itself required the table.

## Distractors

| Policy | Native mixed MSE | Final MSE, native / +64 / +192 | Marker retained %, same order |
|---|---:|---:|---:|
| Random start | 0.66582 | 0.50338 / 0.50162 / 0.50179 | 95.8 / 95.5 / 95.5 |
| Supervised start | 0.65103 | 0.47470 / 0.47411 / 0.47474 | 98.3 / 98.6 / 98.6 |
| Supervised checkpoint | 0.65676 | 0.48619 / 0.48582 / 0.48555 | 78.1 / 77.8 / 78.1 |
| Continued supervision | 0.65733 | 0.48889 / 0.49139 / 0.49429 | 75.0 / 74.0 / 74.3 |

| Supervised-start RL minus | Mixed MSE [95%] | Final MSE at +192 [95%] |
|---|---:|---:|
| Random start | -0.01478 [-0.02533, -0.00460] | -0.02705 [-0.04742, -0.00756] |
| Supervised checkpoint | -0.00573 [-0.01475, +0.00343] | -0.01081 [-0.02670, +0.00576] |
| Continued supervision | -0.00629 [-0.01370, +0.00121] | -0.01955 [-0.03569, -0.00335] |

Supervised-start sparse continuation evaluated 9,317,382 memory forecasts on average, or 15.4% of one table. The starting selector itself required the table.

Mixed risk gives half the weight to the final forecast and half to the mean of earlier ones. Each forecast averages +6 and +12 feature MSE. Negative error changes favor the supervised-start RL policy. Paired percentile intervals use 20,000 bootstrap draws of 32 development families with siblings and all three fits kept together. Intervals condition on these fits. No multiplicity correction or confirmation data.
