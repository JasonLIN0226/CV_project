# PushT visual supervision audit · v5c · additional

[Estimator definitions and limitations](../signal_protocol.md) · [All paired intervals, per-seed and per-family values](signal_additional.json)

Terminal error averages both horizons. B is error in the family-average forecast. S is target variation within each family. G is the sibling-specific squared-error benefit of making distinct predictions. MSE equals B + S − G. Near measures how often the true sibling is the closest target. A6.cue restricts the full-history reader to two slots.

| Readout | MSE | B | S | G [95% interval] | Near |
|---|---:|---:|---:|---:|---:|
| A5 | 0.559440 | 0.168145 | 0.391299 | +0.000005 [-0.000003, +0.000018] | 0.333 |
| A5.masked | 0.558308 | 0.167009 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A5.cue | 0.559480 | 0.168098 | 0.391299 | -0.000082 [-0.000246, +0.000084] | 0.333 |
| A5.wrong_cue | 0.559821 | 0.168098 | 0.391299 | -0.000423 [-0.000608, -0.000232] | 0.333 |
| A5.wrong_own | 0.559440 | 0.168145 | 0.391299 | +0.000005 [-0.000003, +0.000018] | 0.333 |
| joint_adapter | 0.562366 | 0.171065 | 0.391299 | -0.000002 [-0.000006, +0.000001] | 0.333 |
| joint_adapter.masked | 0.562471 | 0.171171 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| joint_adapter.cue | 0.562278 | 0.171075 | 0.391299 | +0.000097 [-0.000018, +0.000213] | 0.337 |
| joint_adapter.wrong_cue | 0.562532 | 0.171075 | 0.391299 | -0.000157 [-0.000233, -0.000083] | 0.330 |
| joint_adapter.wrong_own | 0.562371 | 0.171065 | 0.391299 | -0.000007 [-0.000018, +0.000000] | 0.333 |
| A7 | 0.562915 | 0.171618 | 0.391299 | +0.000002 [+0.000000, +0.000005] | 0.333 |
| A7.masked | 0.562972 | 0.171673 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |
| A7.cue | 0.562761 | 0.171564 | 0.391299 | +0.000102 [-0.000014, +0.000221] | 0.333 |
| A7.wrong_cue | 0.563026 | 0.171564 | 0.391299 | -0.000163 [-0.000242, -0.000084] | 0.333 |
| A7.wrong_own | 0.562915 | 0.171618 | 0.391299 | +0.000002 [+0.000000, +0.000005] | 0.333 |
| joint_empty | 0.564939 | 0.173639 | 0.391299 | +0.000000 [+0.000000, +0.000000] | 0.333 |

## Forecast differences

Negative MSE differences favor the first history. Positive changes in G indicate a larger gain from making sibling-specific predictions. A wrong history comes from another sibling with identical timestamps.

| Contrast | MSE | B | G |
|---|---:|---:|---:|
| A5 own_minus_masked | +0.001132 [+0.000279, +0.002120] | +0.001137 [+0.000283, +0.002124] | +0.000005 [-0.000003, +0.000018] |
| A5 own_minus_wrong | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| A5 cue_minus_masked | +0.001172 [+0.000561, +0.001812] | +0.001089 [+0.000486, +0.001706] | -0.000082 [-0.000246, +0.000084] |
| A5 cue_minus_wrong | -0.000341 [-0.000636, -0.000044] | +0.000000 [+0.000000, +0.000000] | +0.000341 [+0.000044, +0.000636] |
| joint_adapter own_minus_masked | -0.000105 [-0.000406, +0.000197] | -0.000107 [-0.000407, +0.000194] | -0.000002 [-0.000006, +0.000001] |
| joint_adapter own_minus_wrong | -0.000005 [-0.000013, +0.000000] | +0.000000 [-0.000001, +0.000001] | +0.000006 [+0.000000, +0.000014] |
| joint_adapter cue_minus_masked | -0.000193 [-0.000530, +0.000161] | -0.000096 [-0.000363, +0.000189] | +0.000097 [-0.000018, +0.000213] |
| joint_adapter cue_minus_wrong | -0.000254 [-0.000420, -0.000095] | +0.000000 [+0.000000, +0.000000] | +0.000254 [+0.000095, +0.000420] |
| A7 own_minus_masked | -0.000057 [-0.000370, +0.000258] | -0.000055 [-0.000369, +0.000261] | +0.000002 [+0.000000, +0.000005] |
| A7 own_minus_wrong | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| A7 cue_minus_masked | -0.000211 [-0.000552, +0.000148] | -0.000109 [-0.000379, +0.000180] | +0.000102 [-0.000014, +0.000221] |
| A7 cue_minus_wrong | -0.000264 [-0.000436, -0.000098] | +0.000000 [+0.000000, +0.000000] | +0.000264 [+0.000098, +0.000436] |

## Two-slot pairs

A hit retains any marked frame. A negative hit-minus-miss difference favors cue retention. Uniform and stochastic rates are expectations. Best is the privileged hindsight minimum. A heterogeneous choice of companion frames or age can affect the cue contrasts.

| Reader | Uniform hit | Stochastic hit | Greedy hit | Best hit |
|---|---:|---:|---:|---:|
| A5 | +0.118592 [+0.117040, +0.120111] | +0.000005 [+0.000001, +0.000012] | +0.000000 [+0.000000, +0.000000] | +0.250000 [+0.190972, +0.309028] |
| joint_adapter | +0.118592 [+0.117040, +0.120111] | +0.000322 [+0.000000, +0.000963] | +0.006944 [+0.000000, +0.017361] | +0.256944 [+0.208333, +0.305556] |
| A7 | +0.118592 [+0.117040, +0.120111] | +0.000074 [+0.000001, +0.000188] | +0.000000 [+0.000000, +0.000000] | +0.256944 [+0.208333, +0.309028] |

| Reader | Mean hit − miss | Best hit − miss | Greedy − uniform | Greedy − best |
|---|---:|---:|---:|---:|
| A5 | -0.000054 [-0.000216, +0.000102] | +0.000691 [+0.000529, +0.000862] | +0.000002 [-0.000224, +0.000228] | +0.005343 [+0.004932, +0.005785] |
| joint_adapter | -0.000092 [-0.000182, -0.000002] | +0.000540 [+0.000425, +0.000656] | -0.000020 [-0.000152, +0.000110] | +0.003197 [+0.003005, +0.003393] |
| A7 | -0.000095 [-0.000186, -0.000003] | +0.000557 [+0.000437, +0.000679] | +0.000048 [-0.000102, +0.000195] | +0.003324 [+0.003100, +0.003544] |

Intervals resample 32 physical families, conditional on the fixed reader and selector seeds. These post-fit diagnostics use development data and the action sequence from the recorded episodes.
