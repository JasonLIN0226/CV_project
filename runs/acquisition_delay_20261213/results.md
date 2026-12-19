# B6 · Short-to-long training on frozen A6 (complete seed grid)

Development only. 9 matched world-model and selector seeds per rendering, 32 physical families, three siblings per family. See the [fixed protocol](protocol.md).

The planned distractor comparison did not establish lower mixed MSE against both controls.

Each row measures the training objective at epoch 30 under greedy deployment. Differences subtract the indicated control from increasing delay. Negative favors increasing. Intervals resample families jointly over the fixed seed grid. Secondary contrasts are exploratory.

| Rendering | Evaluation | Objective | Native | Shuffled | Increasing | Δ vs native, 95% CI | Δ vs shuffled, 95% CI |
|---|---|---|---:|---:|---:|---:|---:|
| v5b | native | terminal | 0.534540 | 0.445380 | 0.447287 | -0.087253 [-0.107560, -0.067366] | +0.001908 [-0.002958, +0.007882] |
| v5b | native | mixed | 0.679986 | 0.648970 | 0.636930 | -0.043056 [-0.051651, -0.033704] | -0.012040 [-0.016641, -0.007250] |
| v5b | long | terminal | 0.539989 | 0.447938 | 0.448268 | -0.091721 [-0.117801, -0.068804] | +0.000330 [-0.003577, +0.004009] |
| v5b | long | mixed | 0.674970 | 0.649621 | 0.637772 | -0.037199 [-0.046943, -0.026915] | -0.011850 [-0.016378, -0.007488] |
| v5c | native | terminal | 0.497607 | 0.496472 | 0.491233 | -0.006374 [-0.013293, +0.000447] | -0.005239 [-0.011853, +0.001613] |
| v5c | native | mixed | 0.663144 | 0.663642 | 0.659638 | -0.003506 [-0.007374, +0.000143] | -0.004005 [-0.008892, +0.000470] |
| v5c | long | terminal | 0.505067 | 0.500549 | 0.490716 | -0.014351 [-0.020422, -0.008554] | -0.009833 [-0.016094, -0.003563] |
| v5c | long | mixed | 0.665752 | 0.664450 | 0.655108 | -0.010645 [-0.014220, -0.007277] | -0.009343 [-0.013990, -0.004708] |

## Mixed training on the original queries

Hit means the deployed pair contains any of the three display frames. The exact stochastic policy weights every legal continuation. Greedy deployment takes one at each step.

| Rendering | Schedule | Final MSE | Earlier MSE | Mixed MSE | Hit | Stochastic mixed MSE |
|---|---|---:|---:|---:|---:|---:|
| v5b | native | 0.534555 | 0.825418 | 0.679986 | 88.7% | 0.679861 |
| v5b | increasing | 0.457387 | 0.816473 | 0.636930 | 100.0% | 0.636635 |
| v5b | shuffled | 0.469454 | 0.828486 | 0.648970 | 99.3% | 0.648660 |
| v5c | native | 0.498379 | 0.827908 | 0.663144 | 95.5% | 0.663054 |
| v5c | increasing | 0.491267 | 0.828008 | 0.659638 | 95.6% | 0.659714 |
| v5c | shuffled | 0.499429 | 0.827856 | 0.663642 | 95.9% | 0.663635 |

## Credit at the last display frame

Mixed training, epoch 30. Natural occupancies weight arrival in each incoming pair. The fixed pool always contains frames 0 and 1 before the new frame arrives. Survival conditions on keeping this specific display frame initially. The norm covers the complete trajectory gradient before clipping. These measurements use 24 training families.

| Rendering | Schedule | Pool | Acceptance | Survival | Final gain | Earlier penalty | Gradient norm |
|---|---|---|---:|---:|---:|---:|---:|
| v5b | native | natural | 64.1% | 81.3% | 0.013609 | -0.003426 | 0.0515 |
| v5b | native | standard | 97.8% | 87.6% | 0.361298 | 0.059937 | 0.0515 |
| v5b | increasing | natural | 50.8% | 58.7% | 0.002066 | 0.000648 | 0.0674 |
| v5b | increasing | standard | 100.0% | 100.0% | 0.405445 | 0.069169 | 0.0674 |
| v5b | shuffled | natural | 45.8% | 70.6% | 0.005083 | 0.001798 | 0.223 |
| v5b | shuffled | standard | 99.7% | 98.5% | 0.398572 | 0.065685 | 0.223 |
| v5c | native | natural | 58.0% | 88.3% | -0.001323 | 0.005665 | 0.0237 |
| v5c | native | standard | 99.4% | 82.0% | 0.245603 | 0.014929 | 0.0237 |
| v5c | increasing | natural | 60.9% | 87.9% | -0.005254 | 0.007692 | 0.0701 |
| v5c | increasing | standard | 99.9% | 89.1% | 0.265002 | 0.014228 | 0.0701 |
| v5c | shuffled | natural | 62.5% | 91.1% | 0.001423 | 0.006939 | 0.0984 |
| v5c | shuffled | standard | 99.3% | 83.3% | 0.241005 | 0.014720 | 0.0984 |

## Accounting

Each selector has 329,985 parameters and two retained slots totaling 1,056 bytes in addition to the common recent window. All arms use 1,350 updates and 110,094,291,763,200 linear-layer multiply-accumulates in those updates. Each epoch includes 56,916,804 reachable decision nodes. The scheduler and gradient checks are outside that update count.

Native alone requires 60,455,316 training pair forecasts per seed combination in addition to the archived terminal table. The full study also computes four modified tables and independently checks their terminal values. Both variable schedules share that bank. Each pair forecast emits two horizons. The table counts exclude direct FIFO verification calls, recorded separately in the accompanying JSON. We reused simulator replays and I-JEPA encodings. This transfer required zero new simulator interactions.

| Rendering | Training pair forecasts | Development pair forecasts | Table seconds | Epoch scoring seconds | Credit seconds |
|---|---:|---:|---:|---:|---:|
| v5b | 2,847,979,332 | 37,431,936 | 264.3 | 313.1 | 131.3 |
| v5c | 2,847,979,332 | 37,431,936 | 263.6 | 312.2 | 130.5 |

The [per-delay archive](results.csv.gz) contains the local terms by training epoch, seed, schedule, trajectory delay and pool. Stochastic risk columns refer to the original policy from the start of the trajectory. The fixed pool changes the local diagnostic only.

Moving the display to reset changes initial competition for slots. These measurements cover forecast error on reused development families. They cannot establish generalization to new families or improved physical decisions.
