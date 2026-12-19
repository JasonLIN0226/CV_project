# L2M-style full-forecast imitation on PushT

[Design](protocol.md) · [Observed-future transfer](../acquisition_transfer_20261212/results.md) · [Machine-readable paired effects](summary.json)

This study isolates the full-forecast target inspired by Learning-to-Memorize. Both arms use the project's selector, frozen reader and exact dynamic program. Both are evaluated against observed futures.

## Primary comparison

Observed-trained minus imitation-trained greedy terminal MSE. Negative values favor observed-future training. Intervals crossing zero are inconclusive.

- v5b -0.014875 [-0.034992, +0.003992], inconclusive.
- v5c -0.001317 [-0.013345, +0.010111], inconclusive.

Scores average standardized feature MSE across +6 and +12 at each query. The control query is twenty steps earlier.

| Method | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| Observed future | 0.530858 | 0.496255 | 0.887167 | 0.822493 |
| Imitation | 0.545734 | 0.497572 | 0.877800 | 0.819322 |
| Observed stochastic | 0.531070 | 0.496385 | 0.887260 | 0.822627 |
| Imitation stochastic | 0.545761 | 0.497534 | 0.879054 | 0.819329 |
| Original A4 policy | 0.529812 | 0.648987 | 0.908770 | 0.825954 |
| Uniform reservoir | 0.652191 | 0.624381 | 0.870283 | 0.821588 |
| FIFO | 0.675443 | 0.643897 | 0.852589 | 0.819998 |
| First two | 0.681029 | 0.650004 | 0.846831 | 0.820382 |
| First and latest | 0.680274 | 0.648154 | 0.860513 | 0.817859 |
| Max-distance | 0.461111 | 0.560353 | 0.925451 | 0.813531 |
| Masked | 0.654614 | 0.617372 | 0.833295 | 0.798639 |
| Observed, swapped | 0.680707 | 0.625271 | 0.863273 | 0.826722 |
| Imitation, swapped | 0.675245 | 0.624632 | 0.865593 | 0.822563 |
| A0 recent | 0.615466 | 0.561488 | 0.769168 | 0.749243 |
| A-empty | 0.615512 | 0.563393 | 0.793791 | 0.761606 |
| A4 original system | 0.614103 | 0.561563 | 0.792555 | 0.760539 |
| A6 full reference | 0.430916 | 0.460994 | 1.025327 | 0.919532 |

## Terminal paired differences

| First minus second | Clean [95% interval] | Distractors [95% interval] |
|---|---:|---:|
| Observed future − Imitation | -0.014875 [-0.034992, +0.003992] | -0.001317 [-0.013345, +0.010111] |
| Observed stochastic − Imitation stochastic | -0.014690 [-0.034396, +0.003595] | -0.001149 [-0.013147, +0.010088] |
| Observed future − Uniform reservoir | -0.121333 [-0.152404, -0.093427] | -0.128127 [-0.158686, -0.099048] |
| Observed future − FIFO | -0.144585 [-0.177539, -0.114552] | -0.147642 [-0.182932, -0.114622] |
| Observed future − First two | -0.150171 [-0.185827, -0.117910] | -0.153749 [-0.191035, -0.118241] |
| Observed future − First and latest | -0.149416 [-0.183673, -0.118039] | -0.151899 [-0.187453, -0.118211] |
| Observed future − Max-distance | +0.069747 [+0.044464, +0.095096] | -0.064098 [-0.105536, -0.022938] |
| Observed future − Masked | -0.123756 [-0.157906, -0.092523] | -0.121117 [-0.152730, -0.091123] |
| Observed future − Observed, swapped | -0.149849 [-0.194997, -0.110267] | -0.129016 [-0.171272, -0.090810] |
| Observed future − Original A4 policy | +0.001046 [-0.020214, +0.023038] | -0.152732 [-0.185043, -0.121758] |
| Observed future − A0 recent | -0.084608 [-0.115703, -0.054867] | -0.065233 [-0.090236, -0.041327] |
| Observed future − A4 original system | -0.083244 [-0.113690, -0.053974] | -0.065308 [-0.090260, -0.041195] |
| Observed future − A6 full reference | +0.099943 [+0.062159, +0.136062] | +0.035261 [+0.008386, +0.062132] |
| Imitation − Uniform reservoir | -0.106457 [-0.135408, -0.080836] | -0.126810 [-0.154604, -0.100646] |
| Imitation − FIFO | -0.129710 [-0.161567, -0.101197] | -0.146326 [-0.178456, -0.116520] |
| Imitation − First two | -0.135296 [-0.168753, -0.105103] | -0.152433 [-0.186251, -0.120093] |
| Imitation − First and latest | -0.134541 [-0.167148, -0.105008] | -0.150583 [-0.182642, -0.120135] |
| Imitation − Max-distance | +0.084622 [+0.055272, +0.112096] | -0.062782 [-0.101343, -0.024805] |
| Imitation − Masked | -0.108881 [-0.140785, -0.079946] | -0.119800 [-0.147549, -0.093963] |
| Imitation − Imitation, swapped | -0.129512 [-0.169961, -0.093775] | -0.127061 [-0.165713, -0.090427] |
| Imitation − Original A4 policy | +0.015921 [-0.006567, +0.038478] | -0.151415 [-0.180654, -0.123135] |
| Imitation − A0 recent | -0.069732 [-0.095841, -0.045154] | -0.063917 [-0.085154, -0.043378] |
| Imitation − A4 original system | -0.068369 [-0.094437, -0.043925] | -0.063991 [-0.084954, -0.043609] |
| Imitation − A6 full reference | +0.114818 [+0.075291, +0.151967] | +0.036578 [+0.008190, +0.067002] |

## Control paired differences

| First minus second | Clean [95% interval] | Distractors [95% interval] |
|---|---:|---:|
| Observed future − Imitation | +0.009367 [-0.003669, +0.023335] | +0.003171 [-0.001224, +0.007541] |
| Observed stochastic − Imitation stochastic | +0.008206 [-0.004628, +0.022085] | +0.003298 [-0.001018, +0.007636] |
| Observed future − Uniform reservoir | +0.016883 [-0.008876, +0.042089] | +0.000905 [-0.017930, +0.019100] |
| Observed future − FIFO | +0.034578 [+0.000831, +0.067108] | +0.002496 [-0.022596, +0.026039] |
| Observed future − First two | +0.040335 [+0.009397, +0.070977] | +0.002111 [-0.019474, +0.023210] |
| Observed future − First and latest | +0.026654 [-0.006484, +0.057908] | +0.004634 [-0.018668, +0.027021] |
| Observed future − Max-distance | -0.038285 [-0.063449, -0.012783] | +0.008962 [-0.006688, +0.025848] |
| Observed future − Masked | +0.053872 [+0.027975, +0.080638] | +0.023854 [+0.002871, +0.044342] |
| Observed future − Observed, swapped | +0.023894 [-0.004521, +0.050747] | -0.004229 [-0.023620, +0.016223] |
| Observed future − Original A4 policy | -0.021603 [-0.045128, +0.001220] | -0.003461 [-0.025490, +0.017729] |
| Observed future − A0 recent | +0.117999 [+0.093752, +0.143117] | +0.073250 [+0.058920, +0.088823] |
| Observed future − A4 original system | +0.094612 [+0.070677, +0.119909] | +0.061954 [+0.047110, +0.077823] |
| Observed future − A6 full reference | -0.138160 [-0.168563, -0.106861] | -0.097039 [-0.119124, -0.075370] |
| Imitation − Uniform reservoir | +0.007517 [-0.015813, +0.031638] | -0.002266 [-0.021727, +0.016621] |
| Imitation − FIFO | +0.025211 [-0.006163, +0.056986] | -0.000676 [-0.026537, +0.023396] |
| Imitation − First two | +0.030969 [+0.001635, +0.061190] | -0.001060 [-0.023405, +0.020373] |
| Imitation − First and latest | +0.017287 [-0.012424, +0.046483] | +0.001463 [-0.022621, +0.024620] |
| Imitation − Max-distance | -0.047651 [-0.071579, -0.022455] | +0.005791 [-0.010382, +0.022908] |
| Imitation − Masked | +0.044505 [+0.020061, +0.070721] | +0.020683 [-0.000826, +0.041457] |
| Imitation − Imitation, swapped | +0.012207 [-0.014474, +0.038272] | -0.003241 [-0.023212, +0.017335] |
| Imitation − Original A4 policy | -0.030970 [-0.049732, -0.013397] | -0.006632 [-0.029247, +0.015112] |
| Imitation − A0 recent | +0.108632 [+0.087681, +0.129789] | +0.070079 [+0.055513, +0.085419] |
| Imitation − A4 original system | +0.085245 [+0.064261, +0.106257] | +0.058783 [+0.043767, +0.074682] |
| Imitation − A6 full reference | -0.147527 [-0.174893, -0.119869] | -0.100210 [-0.121576, -0.078829] |

## Descriptive identity

R and I denote the greedy forecasts learned from observed futures and imitation, respectively. T is the frozen dense forecast, Y the observed future. The difference in observed MSE equals the difference in distance to T plus the cross term. Both losses and the cross term reuse the same two selected forecast tensors. This equality makes no assumption about whether T is the conditional mean.

| Quantity | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| MSE(R, T) | +0.180550 [+0.158043, +0.203653] | +0.145535 [+0.125327, +0.168088] | +0.150539 [+0.132935, +0.170001] | +0.105382 [+0.092455, +0.119405] |
| MSE(I, T) | +0.196520 [+0.176687, +0.216913] | +0.151479 [+0.133197, +0.171895] | +0.162253 [+0.144502, +0.180381] | +0.106610 [+0.094089, +0.120194] |
| MSE(T, Y) | +0.430916 [+0.390316, +0.473196] | +0.460994 [+0.420440, +0.503804] | +1.025327 [+0.924572, +1.136210] | +0.919532 [+0.851976, +0.989713] |
| Δ imitation | -0.015970 [-0.040647, +0.007820] | -0.005944 [-0.015455, +0.003000] | -0.011714 [-0.028670, +0.003078] | -0.001228 [-0.006595, +0.003438] |
| 2〈R − I, T − Y〉 | +0.001095 [-0.012580, +0.016453] | +0.004627 [-0.006453, +0.016217] | +0.021080 [-0.000002, +0.042992] | +0.004399 [-0.001444, +0.010885] |
| Δ observed | -0.014875 [-0.034992, +0.003992] | -0.001317 [-0.013345, +0.010111] | +0.009367 [-0.003669, +0.023335] | +0.003171 [-0.001224, +0.007541] |

Largest per-episode, per-horizon absolute residual was 6.66e-16. The identity uses internally consistent forecasts and float64 reductions. Original scores use the transfer job's observed predictions. Small numerical differences are checked independently.

## Training and hardware audit

Calls count logical paired-horizon forecasts per fit. Each arm uses the same pair and recent counts. Imitation additionally forecasts the dense reference once per training episode. Selector updates replay the table without new predictor calls. Pretraining is shared. Timings include table generation and selector fitting, plus dense forecasting for imitation. They exclude file operations and numerical checks.

| Data | Seeds | Pair calls | Recent calls | Extra full calls | Updates | Observed s | Imitation s | Same GPU | Same PyTorch |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| v5b | 17 / 113 | 3,541,392 | 2,880 | 2,880 | 1,350 | 87.37 | 98.04 | False | False |
| v5b | 29 / 127 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.51 | 98.80 | True | True |
| v5b | 43 / 149 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.71 | 98.74 | True | True |
| v5c | 17 / 113 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.96 | 99.09 | True | True |
| v5c | 29 / 127 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.72 | 100.41 | True | True |
| v5c | 43 / 149 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.73 | 87.28 | False | False |

The verification pass adds a FIFO readout and current-context forecast for every training episode in both arms. Imitation also checks twenty directly decoded pairs and four full reference forecasts against its compact cost calculation per fit. The seed ledgers preserve timing, hardware and implementation hashes. Interpret unmatched hardware or PyTorch versions as residual implementation differences.

Both variants reuse the same 32 development families. Intervals use 20,000 paired family bootstrap draws conditional on the three fixed seed pairs and fixed donor swaps. No multiplicity adjustment, new simulator interactions or confirmation environments.
