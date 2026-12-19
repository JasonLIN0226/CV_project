# Independent v5c forecast-content test under the fixed protocol

Results use 32 newly generated physical families and all three fitted seed pairs. Intervals are conditional on those fits. The earlier query is a mandatory adverse-effect check.

[Approved design](../plan.md) · [Paired episode outcomes](outcomes.json)

| Gate | Paired contrast with 95% interval | Passed |
|---|---:|---|
| Final two slots − 0.95 × A0 | -0.019046 [-0.047393, +0.014327] | False |
| Final two slots − 0.95 × A-empty | -0.020231 [-0.048535, +0.013463] | False |
| Final two slots − 1.00 × masked | -0.091540 [-0.123437, -0.059344] | True |
| Final two slots − 1.00 × alternative_sibling | -0.245704 [-0.289406, -0.199473] | True |
| Earlier two slots − 1.05 × A0 | +0.052281 [+0.036055, +0.069392] | False |

All four terminal requirements met — False. Earlier preservation met — False.

| Predictor and memory | Final MSE | Two slots − arm | Earlier MSE | Two slots − arm |
|---|---:|---:|---:|---:|
| A6_two | 0.515860 | — | 0.821615 | — |
| A0 | 0.563058 | -0.047198 [-0.076049, -0.013898] | 0.732699 | +0.088916 [+0.072301, +0.106395] |
| A-empty | 0.564306 | -0.048447 [-0.077307, -0.014793] | 0.747255 | +0.074360 [+0.058408, +0.091025] |
| masked | 0.607400 | -0.091540 [-0.123437, -0.059344] | 0.781686 | +0.039929 [+0.022882, +0.058347] |
| alternative_sibling | 0.761564 | -0.245704 [-0.289406, -0.199473] | 0.821830 | -0.000215 [-0.003452, +0.003396] |
| imitation | 0.515884 | -0.000024 [-0.016700, +0.014905] | 0.820374 | +0.001241 [-0.004124, +0.007168] |
| A4_on_A6 | 0.634470 | -0.118611 [-0.153845, -0.083659] | 0.801467 | +0.020148 [-0.000042, +0.040695] |
| FIFO | 0.626863 | -0.111003 [-0.146696, -0.075017] | 0.799032 | +0.022583 [+0.005708, +0.040715] |
| reservoir | 0.612240 | -0.096380 [-0.126856, -0.065642] | 0.806516 | +0.015099 [-0.001220, +0.031950] |
| max_distance | 0.579537 | -0.063677 [-0.105242, -0.024112] | 0.819682 | +0.001932 [-0.016555, +0.022070] |
| full | 0.492645 | +0.023215 [-0.006808, +0.053243] | 0.933756 | -0.112141 [-0.133333, -0.090823] |

An alternative sibling contributes image content at the primary selector's exact two timestamps. The two donor errors are averaged after separate forecasts. Their planned actions, recent inputs and timing were checked. I-JEPA, the per-horizon output projection, the world model and all three learned selectors remain frozen. The primary adapter saw the full archive during training.

The early clock is twenty frames before the final query. Report this cost separately. The imitation and A4 contrasts are diagnostics. No superiority over learned selectors or control performance is established here.
