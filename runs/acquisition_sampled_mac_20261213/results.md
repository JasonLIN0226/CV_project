# Local Apple GPU comparison of exact and sampled credit

The primary greedy mixed comparison is inconclusive. [Protocol](protocol.md) · [Checks](summary.json)

Same frozen world model, random initialization, observed-future target, mixed training, 1,350 updates and two stored frames. Sampling uses 16 independent paths per history. Both evaluate all logits. Training used MPS and evaluation used CPU. The H200 panel shares data and is reported separately.

| MSE | Exact | Sampled | Exact − sampled [95%] | By world-model seed 29, 43, 17 |
|---|---:|---:|---:|---:|
| Greedy mixed | 0.664807 | 0.661974 | +0.002833 [-0.002532, +0.008328] | -0.00015, +0.00367, +0.00498 |
| Greedy earlier | 0.827676 | 0.827950 | -0.000274 [-0.002971, +0.002480] | +0.00139, -0.00070, -0.00152 |
| Greedy final | 0.501937 | 0.495998 | +0.005939 [-0.004836, +0.016769] | -0.00170, +0.00804, +0.01148 |
| Stochastic final | 0.501789 | 0.495632 | +0.006156 [-0.004770, +0.017123] | -0.00150, +0.00880, +0.01117 |

Each family averages three matched seed pairs and three siblings. Intervals condition on these fits and use 20,000 common resamples of 32 development families. These are forecast errors on distractors. No actions were evaluated.
