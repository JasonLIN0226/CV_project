# Hardware sensitivity of the PushT target comparison

[Design](protocol.md) · [Observed-future transfer](../acquisition_transfer_20261212/results.md) · [Machine-readable paired effects](summary.json)

The [original comparison](../acquisition_imitation_20261212/results.md) remains primary. Only imitation fits with a GPU or PyTorch mismatch incur new training costs. These fits are v5b seed 17, v5c seed 43. All other fits are reused.

This study isolates the full-forecast target inspired by Learning-to-Memorize. Both arms use the project's selector, frozen reader and exact dynamic program. Both are evaluated against observed futures.

## Sensitivity comparison

Observed-trained minus imitation-trained greedy terminal MSE. Negative values favor observed-future training. Intervals crossing zero are inconclusive.

- v5b -0.013827 [-0.030865, +0.003122], inconclusive.
- v5c -0.006059 [-0.019741, +0.007393], inconclusive.

Scores average standardized feature MSE across +6 and +12 at each query. The control query is twenty steps earlier.

| Method | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| Observed future | 0.530858 | 0.496255 | 0.887167 | 0.822493 |
| Imitation | 0.544685 | 0.502314 | 0.889292 | 0.821581 |
| Observed stochastic | 0.531070 | 0.496385 | 0.887260 | 0.822627 |
| Imitation stochastic | 0.544057 | 0.502554 | 0.889878 | 0.821592 |
| Original A4 policy | 0.529812 | 0.648987 | 0.908770 | 0.825954 |
| Uniform reservoir | 0.652191 | 0.624381 | 0.870283 | 0.821588 |
| FIFO | 0.675443 | 0.643897 | 0.852589 | 0.819998 |
| First two | 0.681029 | 0.650004 | 0.846831 | 0.820382 |
| First and latest | 0.680274 | 0.648154 | 0.860513 | 0.817859 |
| Max-distance | 0.461111 | 0.560353 | 0.925451 | 0.813531 |
| Masked | 0.654614 | 0.617372 | 0.833295 | 0.798639 |
| Observed, swapped | 0.680707 | 0.625271 | 0.863273 | 0.826722 |
| Imitation, swapped | 0.674461 | 0.628839 | 0.870593 | 0.822811 |
| A0 recent | 0.615466 | 0.561488 | 0.769168 | 0.749243 |
| A-empty | 0.615512 | 0.563393 | 0.793791 | 0.761606 |
| A4 original system | 0.614103 | 0.561563 | 0.792555 | 0.760539 |
| A6 full reference | 0.430916 | 0.460994 | 1.025327 | 0.919532 |

## Terminal paired differences

| First minus second | Clean [95% interval] | Distractors [95% interval] |
|---|---:|---:|
| Observed future − Imitation | -0.013827 [-0.030865, +0.003122] | -0.006059 [-0.019741, +0.007393] |
| Observed stochastic − Imitation stochastic | -0.012987 [-0.029676, +0.003751] | -0.006169 [-0.019775, +0.006960] |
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
| Imitation − Uniform reservoir | -0.107505 [-0.135970, -0.082081] | -0.122067 [-0.149013, -0.096878] |
| Imitation − FIFO | -0.130758 [-0.162065, -0.102120] | -0.141583 [-0.173423, -0.112196] |
| Imitation − First two | -0.136344 [-0.169420, -0.106322] | -0.147690 [-0.180700, -0.116607] |
| Imitation − First and latest | -0.135589 [-0.167822, -0.106094] | -0.145840 [-0.177147, -0.116562] |
| Imitation − Max-distance | +0.083574 [+0.055073, +0.110088] | -0.058039 [-0.095541, -0.021376] |
| Imitation − Masked | -0.109929 [-0.141245, -0.081172] | -0.115058 [-0.141971, -0.090271] |
| Imitation − Imitation, swapped | -0.129775 [-0.170526, -0.093499] | -0.126525 [-0.163848, -0.091281] |
| Imitation − Original A4 policy | +0.014873 [-0.005989, +0.035502] | -0.146673 [-0.175391, -0.119346] |
| Imitation − A0 recent | -0.070780 [-0.096942, -0.045563] | -0.059174 [-0.080924, -0.038269] |
| Imitation − A4 original system | -0.069417 [-0.095356, -0.044564] | -0.059249 [-0.081141, -0.038090] |
| Imitation − A6 full reference | +0.113770 [+0.074877, +0.149764] | +0.041320 [+0.010628, +0.074007] |

## Control paired differences

| First minus second | Clean [95% interval] | Distractors [95% interval] |
|---|---:|---:|
| Observed future − Imitation | -0.002125 [-0.017332, +0.012412] | +0.000912 [-0.003809, +0.005513] |
| Observed stochastic − Imitation stochastic | -0.002617 [-0.017455, +0.011548] | +0.001035 [-0.003757, +0.005676] |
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
| Imitation − Uniform reservoir | +0.019009 [-0.005087, +0.046386] | -0.000007 [-0.019862, +0.019295] |
| Imitation − FIFO | +0.036703 [+0.005475, +0.069519] | +0.001584 [-0.024579, +0.026350] |
| Imitation − First two | +0.042461 [+0.012685, +0.075938] | +0.001199 [-0.021548, +0.023179] |
| Imitation − First and latest | +0.028779 [-0.001467, +0.059283] | +0.003722 [-0.020877, +0.027294] |
| Imitation − Max-distance | -0.036159 [-0.063959, -0.007095] | +0.008050 [-0.008236, +0.025446] |
| Imitation − Masked | +0.055997 [+0.030004, +0.083911] | +0.022942 [+0.000868, +0.044191] |
| Imitation − Imitation, swapped | +0.018699 [-0.007234, +0.043677] | -0.001230 [-0.021280, +0.019492] |
| Imitation − Original A4 policy | -0.019478 [-0.040513, +0.002881] | -0.004373 [-0.027453, +0.017960] |
| Imitation − A0 recent | +0.120124 [+0.092220, +0.149355] | +0.072338 [+0.057023, +0.088556] |
| Imitation − A4 original system | +0.096737 [+0.068935, +0.125846] | +0.061042 [+0.045228, +0.077934] |
| Imitation − A6 full reference | -0.136035 [-0.169884, -0.100188] | -0.097951 [-0.120074, -0.076214] |

## Descriptive identity

R and I denote the greedy forecasts learned from observed futures and imitation, respectively. T is the frozen dense forecast, Y the observed future. The difference in observed MSE equals the difference in distance to T plus the cross term. Both losses and the cross term reuse the same two selected forecast tensors. This equality makes no assumption about whether T is the conditional mean.

| Quantity | Clean | Distractors | Clean control | Distractor control |
|---|---:|---:|---:|---:|
| MSE(R, T) | +0.180550 [+0.158043, +0.203653] | +0.145535 [+0.125327, +0.168088] | +0.150539 [+0.132935, +0.170001] | +0.105382 [+0.092455, +0.119405] |
| MSE(I, T) | +0.199314 [+0.177127, +0.222751] | +0.156873 [+0.136085, +0.179858] | +0.168224 [+0.148859, +0.188626] | +0.109277 [+0.094632, +0.126064] |
| MSE(T, Y) | +0.430916 [+0.390316, +0.473196] | +0.460994 [+0.420440, +0.503804] | +1.025327 [+0.924572, +1.136210] | +0.919532 [+0.851976, +0.989713] |
| Δ imitation | -0.018764 [-0.048494, +0.008392] | -0.011337 [-0.023552, +0.000352] | -0.017685 [-0.038757, -0.000457] | -0.003895 [-0.011553, +0.002090] |
| 2〈R − I, T − Y〉 | +0.004937 [-0.013778, +0.027491] | +0.005278 [-0.006129, +0.016416] | +0.015559 [-0.005497, +0.038140] | +0.004807 [-0.002313, +0.012719] |
| Δ observed | -0.013827 [-0.030865, +0.003122] | -0.006059 [-0.019741, +0.007393] | -0.002125 [-0.017332, +0.012412] | +0.000912 [-0.003809, +0.005513] |

Largest per-episode, per-horizon absolute residual was 6.66e-16. The identity uses internally consistent forecasts and float64 reductions. Original scores use the transfer job's observed predictions. Small numerical differences are checked independently.

## Training and hardware audit

Calls count logical paired-horizon forecasts per fit. Each arm uses the same pair and recent counts. Imitation additionally forecasts the dense reference once per training episode. Selector updates replay the table without new predictor calls. Pretraining is shared. Timings include table generation and selector fitting, plus dense forecasting for imitation. They exclude file operations and numerical checks.

| Data | Seeds | Pair calls | Recent calls | Extra full calls | Updates | Observed s | Imitation s | Same GPU | Same PyTorch |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| v5b | 17 / 113 | 3,541,392 | 2,880 | 2,880 | 1,350 | 87.37 | 87.02 | True | True |
| v5b | 29 / 127 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.51 | 98.80 | True | True |
| v5b | 43 / 149 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.71 | 98.74 | True | True |
| v5c | 17 / 113 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.96 | 99.09 | True | True |
| v5c | 29 / 127 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.72 | 100.41 | True | True |
| v5c | 43 / 149 | 3,541,392 | 2,880 | 2,880 | 1,350 | 98.73 | 99.76 | True | True |

The verification pass adds a FIFO readout and current-context forecast for every training episode in both arms. Imitation also checks twenty directly decoded pairs and four full reference forecasts against its compact cost calculation per fit. The seed ledgers preserve timing, hardware and implementation hashes. Interpret unmatched hardware or PyTorch versions as residual implementation differences.

Both variants reuse the same 32 development families. Intervals use 20,000 paired family bootstrap draws conditional on the three fixed seed pairs and fixed donor swaps. No multiplicity adjustment, new simulator interactions or confirmation environments.
