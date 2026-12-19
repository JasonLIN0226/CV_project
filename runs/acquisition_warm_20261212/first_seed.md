# Neutral A6 warm start, first paired seed

Interim development readout on frozen world model 17 and selector 113 only. The paired intervals resample 32 families, holding this sole fitted seed fixed. Cold DP receives fewer total selector updates. The warm DP versus supervised start contrast also includes more training. The separate crossover provides the equal-compute test.

| Variant | Cold DP | Supervised start | Warm DP | Warm − cold DP | Warm DP − start |
|---|---:|---:|---:|---:|---:|
| v5b | 0.528853 | 0.466358 | 0.455752 | -0.073101 [-0.106128, -0.041038] | -0.010606 [-0.030765, +0.009040] |
| v5c | 0.492090 | 0.490576 | 0.478541 | -0.013549 [-0.041392, +0.015728] | -0.012035 [-0.034595, +0.014063] |

The primary development analysis requires all three seed pairs. The archived cold checkpoint on v5c used RTX6000 and the new warm fit used H200. Treat the cold comparison as descriptive. The [separate crossover](../acquisition_crossover_20261212/protocol.md) includes an H200 cold refit. [Design](protocol.md) · [Diagnostics](first_seed.json)
