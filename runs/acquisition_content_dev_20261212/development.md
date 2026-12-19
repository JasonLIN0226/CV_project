# Rehearsal on previously examined PushT v5c families

**Development only.** This test reuses 32 families. It estimates no fresh-family effect. Each loss averages the three siblings and three fixed seed pairs. Errors use +6 and +12 standardized feature forecasts.

[Protocol](protocol.md) · [Scores, checkpoint hashes and audits](development.json)

Archived forecast and greedy-path replay passed across all fits — True.

| Gate | Paired contrast with 95% interval | Passed |
|---|---:|---|
| Final two slots − 0.95 × A0 | -0.037159 [-0.061080, -0.014129] | True |
| Final two slots − 0.95 × A-empty | -0.038968 [-0.062519, -0.015991] | True |
| Final two slots − 1.00 × masked | -0.121117 [-0.152472, -0.090799] | True |
| Final two slots − 1.00 × alternative_sibling | -0.280834 [-0.328034, -0.236409] | True |
| Earlier two slots − 1.05 × A0 | +0.035788 [+0.020868, +0.051649] | False |

All four terminal requirements met — True. Earlier preservation met — False.

| Predictor and memory | Final MSE | Two slots − arm | Earlier MSE | Two slots − arm |
|---|---:|---:|---:|---:|
| A6_two | 0.496255 | — | 0.822493 | — |
| A0 | 0.561488 | -0.065233 [-0.089918, -0.041269] | 0.749243 | +0.073250 [+0.058827, +0.088796] |
| A-empty | 0.563393 | -0.067138 [-0.091674, -0.043142] | 0.761606 | +0.060887 [+0.045616, +0.077141] |
| masked | 0.617372 | -0.121117 [-0.152472, -0.090799] | 0.798639 | +0.023854 [+0.003416, +0.044236] |
| alternative_sibling | 0.777089 | -0.280834 [-0.328034, -0.236409] | 0.821630 | +0.000863 [-0.001099, +0.002887] |
| imitation | 0.502314 | -0.006059 [-0.019741, +0.007347] | 0.821581 | +0.000912 [-0.003906, +0.005496] |
| A4_on_A6 | 0.648987 | -0.152732 [-0.184475, -0.121501] | 0.825954 | -0.003461 [-0.024987, +0.017463] |
| FIFO | 0.643897 | -0.147642 [-0.182462, -0.114478] | 0.819998 | +0.002496 [-0.021875, +0.025807] |
| reservoir | 0.624381 | -0.128127 [-0.158417, -0.098582] | 0.821588 | +0.000905 [-0.017382, +0.018999] |
| max_distance | 0.560353 | -0.064098 [-0.105992, -0.023407] | 0.813531 | +0.008962 [-0.006721, +0.025433] |
| full | 0.460994 | +0.035261 [+0.008357, +0.062442] | 0.919532 | -0.097039 [-0.119498, -0.075811] |

An alternative sibling contributes image content at the primary selector's exact two timestamps. The two donor errors are averaged after separate forecasts. Their planned actions, recent inputs and timing were checked. I-JEPA, the per-horizon output projection, the world model and all three learned selectors remain frozen. The primary adapter saw the full archive during training.

The early clock is twenty frames before the final query. Report this cost separately. The imitation and A4 contrasts are diagnostics. No superiority over learned selectors or control performance is established here.
