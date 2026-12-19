# Dense reader, two retained observations

[Development protocol](protocol.md) · [All contrasts, horizons, seeds and costs](summary.json) · [Reader pretraining](../acquisition_pusht_20261212/results.md)

Lower MSE is better. The original A4 policy and refitted DP use the same frozen A6 reader with two slots. A4 original system uses its own sparse-trained reader. Only A6 full reference sees all eligible history at evaluation. The control query occurs twenty frames earlier. All forecast errors average +6 and +12 across all standardized coordinates.

## Primary comparison

- v5b refitting was inconclusive, +0.001046 [-0.020214, +0.023038]. The comparison showed no established advantage over all simple rules. The observed best simple rule was Max-distance. The two-slot readout had both content checks passed.
- v5c refitting improved, -0.152732 [-0.185043, -0.121758]. The comparison showed lower than all five simple rules. The observed best simple rule was Max-distance. The two-slot readout had both content checks passed.

## Prediction errors

| Method | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| A0 recent | 0.615466 | 0.561488 | 0.769168 | 0.749243 |
| A-empty | 0.615512 | 0.563393 | 0.793791 | 0.761606 |
| A4 original system | 0.614103 | 0.561563 | 0.792555 | 0.760539 |
| A6 full reference | 0.430916 | 0.460994 | 1.025327 | 0.919532 |
| Original A4 policy | 0.529812 | 0.648987 | 0.908770 | 0.825954 |
| Refitted DP | 0.530858 | 0.496255 | 0.887167 | 0.822493 |
| Refitted stochastic | 0.531070 | 0.496385 | 0.887260 | 0.822627 |
| Uniform reservoir | 0.652191 | 0.624381 | 0.870283 | 0.821588 |
| FIFO | 0.675443 | 0.643897 | 0.852589 | 0.819998 |
| First two | 0.681029 | 0.650004 | 0.846831 | 0.820382 |
| First and latest | 0.680274 | 0.648154 | 0.860513 | 0.817859 |
| Max-distance | 0.461111 | 0.560353 | 0.925451 | 0.813531 |
| Masked | 0.654614 | 0.617372 | 0.833295 | 0.798639 |
| Refitted, swapped | 0.680707 | 0.625271 | 0.863273 | 0.826722 |
| Original policy, swapped | 0.677258 | 0.640673 | 0.856841 | 0.812585 |
| fifo_swap | 0.667690 | 0.631425 | 0.851468 | 0.813053 |
| first_swap | 0.668806 | 0.634908 | 0.850060 | 0.814678 |
| spread_swap | 0.668234 | 0.637545 | 0.856635 | 0.813989 |
| diversity_swap | 0.685035 | 0.640259 | 0.876060 | 0.821053 |

## Terminal paired effects

| First minus second | Clean [95% interval] | Distractors [95% interval] |
|---|---:|---:|
| Refitted DP − Original A4 policy | +0.001046 [-0.020214, +0.023038] | -0.152732 [-0.185043, -0.121758] |
| Refitted DP − A0 recent | -0.084608 [-0.115703, -0.054867] | -0.065233 [-0.090236, -0.041327] |
| Refitted DP − A-empty | -0.084654 [-0.114476, -0.055641] | -0.067138 [-0.091706, -0.043127] |
| Refitted DP − A4 original system | -0.083244 [-0.113690, -0.053974] | -0.065308 [-0.090260, -0.041195] |
| Refitted DP − A6 full reference | +0.099943 [+0.062159, +0.136062] | +0.035261 [+0.008386, +0.062132] |
| Refitted DP − Refitted stochastic | -0.000212 [-0.001160, +0.000781] | -0.000130 [-0.000647, +0.000305] |
| Refitted DP − Uniform reservoir | -0.121333 [-0.152404, -0.093427] | -0.128127 [-0.158686, -0.099048] |
| Refitted DP − FIFO | -0.144585 [-0.177539, -0.114552] | -0.147642 [-0.182932, -0.114622] |
| Refitted DP − First two | -0.150171 [-0.185827, -0.117910] | -0.153749 [-0.191035, -0.118241] |
| Refitted DP − First and latest | -0.149416 [-0.183673, -0.118039] | -0.151899 [-0.187453, -0.118211] |
| Refitted DP − Max-distance | +0.069747 [+0.044464, +0.095096] | -0.064098 [-0.105536, -0.022938] |
| Refitted DP − Masked | -0.123756 [-0.157906, -0.092523] | -0.121117 [-0.152730, -0.091123] |
| Refitted DP − Refitted, swapped | -0.149849 [-0.194997, -0.110267] | -0.129016 [-0.171272, -0.090810] |
| Original A4 policy − Masked | -0.124802 [-0.151215, -0.098877] | +0.031615 [+0.022767, +0.041048] |
| Original A4 policy − Original policy, swapped | -0.147445 [-0.176504, -0.117940] | +0.008313 [-0.005864, +0.022401] |
| Original A4 policy − A4 original system | -0.084290 [-0.106779, -0.061716] | +0.087424 [+0.070632, +0.105031] |
| Original A4 policy − A0 recent | -0.085654 [-0.109340, -0.062247] | +0.087499 [+0.071014, +0.104640] |
| FIFO − Masked | +0.020829 [+0.013884, +0.028449] | +0.026525 [+0.017400, +0.037273] |
| FIFO − fifo_swap | +0.007753 [-0.004576, +0.020177] | +0.012472 [-0.001676, +0.025852] |
| First two − Masked | +0.026415 [+0.016471, +0.037577] | +0.032633 [+0.021941, +0.044598] |
| First two − first_swap | +0.012223 [-0.002387, +0.027285] | +0.015096 [-0.000872, +0.031575] |
| First and latest − Masked | +0.025660 [+0.016929, +0.034321] | +0.030782 [+0.021277, +0.041626] |
| First and latest − spread_swap | +0.012040 [-0.003082, +0.027464] | +0.010609 [-0.003191, +0.024363] |
| Max-distance − Masked | -0.193503 [-0.232187, -0.154244] | -0.057019 [-0.090902, -0.023187] |
| Max-distance − diversity_swap | -0.223924 [-0.272329, -0.174703] | -0.079906 [-0.119477, -0.042160] |

## Control paired effects

| First minus second | Clean [95% interval] | Distractors [95% interval] |
|---|---:|---:|
| Refitted DP − Original A4 policy | -0.021603 [-0.045128, +0.001220] | -0.003461 [-0.025490, +0.017729] |
| Refitted DP − A0 recent | +0.117999 [+0.093752, +0.143117] | +0.073250 [+0.058920, +0.088823] |
| Refitted DP − A-empty | +0.093376 [+0.069222, +0.118852] | +0.060887 [+0.045673, +0.077146] |
| Refitted DP − A4 original system | +0.094612 [+0.070677, +0.119909] | +0.061954 [+0.047110, +0.077823] |
| Refitted DP − A6 full reference | -0.138160 [-0.168563, -0.106861] | -0.097039 [-0.119124, -0.075370] |
| Refitted DP − Refitted stochastic | -0.000093 [-0.000937, +0.000767] | -0.000134 [-0.000344, +0.000015] |
| Refitted DP − Uniform reservoir | +0.016883 [-0.008876, +0.042089] | +0.000905 [-0.017930, +0.019100] |
| Refitted DP − FIFO | +0.034578 [+0.000831, +0.067108] | +0.002496 [-0.022596, +0.026039] |
| Refitted DP − First two | +0.040335 [+0.009397, +0.070977] | +0.002111 [-0.019474, +0.023210] |
| Refitted DP − First and latest | +0.026654 [-0.006484, +0.057908] | +0.004634 [-0.018668, +0.027021] |
| Refitted DP − Max-distance | -0.038285 [-0.063449, -0.012783] | +0.008962 [-0.006688, +0.025848] |
| Refitted DP − Masked | +0.053872 [+0.027975, +0.080638] | +0.023854 [+0.002871, +0.044342] |
| Refitted DP − Refitted, swapped | +0.023894 [-0.004521, +0.050747] | -0.004229 [-0.023620, +0.016223] |
| Original A4 policy − Masked | +0.075475 [+0.047740, +0.102875] | +0.027315 [+0.018519, +0.036107] |
| Original A4 policy − Original policy, swapped | +0.051929 [+0.026044, +0.076277] | +0.013369 [+0.002463, +0.024322] |
| Original A4 policy − A4 original system | +0.116215 [+0.085371, +0.148943] | +0.065415 [+0.049130, +0.081242] |
| Original A4 policy − A0 recent | +0.139602 [+0.108706, +0.172835] | +0.076711 [+0.060708, +0.092279] |
| FIFO − Masked | +0.019294 [+0.001327, +0.037779] | +0.021359 [+0.013374, +0.029696] |
| FIFO − fifo_swap | +0.001121 [-0.020010, +0.023200] | +0.006944 [-0.003492, +0.018132] |
| First two − Masked | +0.013536 [-0.004207, +0.031284] | +0.021743 [+0.014088, +0.029379] |
| First two − first_swap | -0.003228 [-0.026674, +0.021171] | +0.005704 [-0.002351, +0.014045] |
| First and latest − Masked | +0.027218 [+0.008408, +0.046290] | +0.019220 [+0.011447, +0.027156] |
| First and latest − spread_swap | +0.003878 [-0.019417, +0.026862] | +0.003870 [-0.006367, +0.014931] |
| Max-distance − Masked | +0.092156 [+0.059894, +0.125416] | +0.014892 [+0.000919, +0.027535] |
| Max-distance − diversity_swap | +0.049392 [+0.014935, +0.082337] | -0.007522 [-0.019986, +0.005518] |

## Incremental fitting and deployment costs

The initial A6 training used dense histories. Each new selector update reuses the frozen pair table. Two slots occupy 1,056 additional persistent bytes. Latency is measured per padded batch of 96 episodes, excluding feature extraction and final target projection. No simulator interactions occurred.

| Variant | Reader / selector | Hardware | Pair forecasts | Recent calls | Selector updates | Table s | Fit s | Selector ms | Readout ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| v5b | 17 / 113 | NVIDIA H200 | 3,541,392 | 2,880 | 1,350 | 0.446 | 86.93 | 26.694 | 0.611 |
| v5b | 29 / 127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3,541,392 | 2,880 | 1,350 | 1.564 | 96.94 | 18.248 | 0.439 |
| v5b | 43 / 149 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3,541,392 | 2,880 | 1,350 | 1.572 | 97.14 | 18.288 | 0.440 |
| v5c | 17 / 113 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3,541,392 | 2,880 | 1,350 | 1.666 | 97.30 | 18.307 | 0.440 |
| v5c | 29 / 127 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3,541,392 | 2,880 | 1,350 | 1.473 | 97.25 | 18.296 | 0.441 |
| v5c | 43 / 149 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 3,541,392 | 2,880 | 1,350 | 1.486 | 97.25 | 18.209 | 0.446 |

Intervals use 20,000 bootstrap draws of 32 development families with siblings and three paired seeds held together. They are conditional on fitted seeds and fixed swaps, with no multiple-comparison adjustment. The two variants share physical families. These exploratory findings concern forecast error on recorded trajectories. They do not establish control success or independent generalization.
