# PushT visual supervision audit · v5c · initial

[Estimator definitions and limitations](../signal_protocol.md) · [All paired intervals, per-seed and per-family values](signal_initial.json)

Terminal error averages both horizons. B is error in the family-average forecast. S is target variation within each family. G is the sibling-specific squared-error benefit of making distinct predictions. MSE equals B + S − G. Near measures how often the true sibling is the closest target. A6.cue restricts the full-history reader to two slots.

| Readout | MSE | B | S | G [95% interval] | Near |
|---|---:|---:|---:|---:|---:|
| A0 | 0.561488 | 0.170189 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A-empty | 0.563393 | 0.172093 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A4 | 0.561563 | 0.170261 | 0.391299 | -0.000002 [-0.000017, +0.000009] | 0.333 |
| A4.masked | 0.561508 | 0.170209 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A4.cue | 0.561404 | 0.170191 | 0.391299 | +0.000086 [-0.000011, +0.000184] | 0.340 |
| A4.wrong_cue | 0.561602 | 0.170191 | 0.391299 | -0.000112 [-0.000175, -0.000048] | 0.326 |
| A4.wrong_own | 0.561560 | 0.170258 | 0.391299 | -0.000003 [-0.000014, +0.000007] | 0.333 |
| A6 | 0.460994 | 0.232817 | 0.391299 | +0.163122 [+0.126655, +0.199667] | 0.753 |
| A6.masked | 0.617372 | 0.226072 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A6.cue | 0.509117 | 0.222875 | 0.391299 | +0.105058 [+0.086660, +0.123850] | 0.604 |
| A6.wrong_cue | 0.772719 | 0.222875 | 0.391299 | -0.158545 [-0.187119, -0.131168] | 0.219 |
| A6.wrong_own | 0.983197 | 0.232817 | 0.391299 | -0.359081 [-0.422082, -0.300674] | 0.146 |

## Forecast differences

Negative MSE differences favor the first history. Positive changes in G indicate a larger gain from making sibling-specific predictions. A wrong history comes from another sibling with identical timestamps.

| Contrast | MSE | B | G |
|---|---:|---:|---:|
| A4 own_minus_masked | +0.000055 [-0.000211, +0.000321] | +0.000053 [-0.000213, +0.000318] | -0.000002 [-0.000017, +0.000009] |
| A4 own_minus_wrong | +0.000003 [-0.000001, +0.000010] | +0.000004 [+0.000000, +0.000009] | +0.000001 [-0.000004, +0.000006] |
| A4 cue_minus_masked | -0.000104 [-0.000389, +0.000192] | -0.000018 [-0.000242, +0.000214] | +0.000086 [-0.000011, +0.000184] |
| A4 cue_minus_wrong | -0.000198 [-0.000341, -0.000056] | +0.000000 [+0.000000, +0.000000] | +0.000198 [+0.000056, +0.000341] |
| A6 own_minus_masked | -0.156378 [-0.200813, -0.113290] | +0.006744 [-0.016710, +0.031733] | +0.163122 [+0.126655, +0.199667] |
| A6 own_minus_wrong | -0.522203 [-0.613298, -0.436573] | +0.000000 [+0.000000, +0.000000] | +0.522203 [+0.436573, +0.613298] |
| A6 cue_minus_masked | -0.108255 [-0.134164, -0.083022] | -0.003197 [-0.021542, +0.014391] | +0.105058 [+0.086660, +0.123850] |
| A6 cue_minus_wrong | -0.263603 [-0.306970, -0.221777] | +0.000000 [+0.000000, +0.000000] | +0.263603 [+0.221777, +0.306970] |

## Two-slot pairs

A hit retains any marked frame. A negative hit-minus-miss difference favors cue retention. Uniform and stochastic rates are expectations. Best is the privileged hindsight minimum. A heterogeneous choice of companion frames or age can affect the cue contrasts.

| Reader | Uniform hit | Stochastic hit | Greedy hit | Best hit |
|---|---:|---:|---:|---:|
| A4 | +0.118592 [+0.117040, +0.120111] | +0.000002 [+0.000000, +0.000004] | +0.006944 [+0.000000, +0.017361] | +0.239583 [+0.190972, +0.288194] |

| Reader | Mean hit − miss | Best hit − miss | Greedy − uniform | Greedy − best |
|---|---:|---:|---:|---:|
| A4 | -0.000058 [-0.000135, +0.000018] | +0.000486 [+0.000392, +0.000581] | +0.000091 [-0.000015, +0.000208] | +0.002732 [+0.002552, +0.002920] |

Intervals resample 32 physical families, conditional on the fixed reader and selector seeds. These post-fit diagnostics use development data and the action sequence from the recorded episodes.
