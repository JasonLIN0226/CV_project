# Frozen-reader diagnostics and coadaptation

[Protocol](coadaptation.md) · [Paired family intervals and seed-specific scores](round_summary.json)

All results use the same 32 development families, three siblings and three fixed seed pairs. MSE averages both horizons across all standardized feature coordinates. Cue and hindsight results use privileged information solely in a separate evaluation process. A hit means the learned policy kept at least one annotated cue frame.

## v5b

The input projection preserves 70.69% of the squared differences between siblings' standardized marked observations before whitening. The output subspace preserves 94.71% of sibling target variation. Within-family target variation alone imposes MSE of 0.42101 for a common forecast and 0.02227 for a reader restricted to the output subspace even with ideal history. Both bounds condition on the observed source families and uniformly weighted siblings.

### Terminal

| Arm | Own | Common | Masked | Random | FIFO | Cue | Wrong sibling cue | Best pair in hindsight | Cue hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 | 0.614103 | 0.614103 | 0.613978 | 0.614131 | 0.614199 | 0.614055 | 0.614482 | 0.611724 | 0.659722 |
| A6_restricted | 0.529812 | 0.529812 | 0.654614 | 0.652191 | 0.675443 | 0.561384 | 0.783775 | 0.366786 | 0.659722 |
| C0_3 | 0.614074 | 0.614103 | 0.613978 | 0.614131 | 0.614199 | 0.614055 | 0.614482 | 0.611724 | 0.677083 |
| C1_3 | 0.685609 | 0.717035 | 0.671258 | 0.718346 | 0.701084 | 0.723385 | 0.728898 | 0.652023 | 0.086806 |
| C2_3 | 0.715673 | 0.857152 | 0.682146 | 0.816846 | 0.770444 | 0.918848 | 0.941819 | 0.661379 | 0.093750 |
| adapter_only_3 | 0.701501 | 0.701501 | 0.689654 | 0.742284 | 0.744498 | 0.677680 | 0.738650 | 0.639159 | 0.659722 |

| Paired contrast | Mean [95% interval] |
|---|---:|
| C2_3 minus C1_3.own | +0.030064 [+0.013949, +0.049212] |
| C2_3 minus C1_3.common | +0.140117 [+0.096716, +0.193440] |
| C2_3 minus C1_3.common_penalty | +0.129230 [+0.084663, +0.184657] |
| C2_3 minus C1_3.cue_penalty | +0.184575 [+0.125965, +0.253943] |
| C1_3 minus C0_3.own | +0.071535 [+0.050858, +0.100644] |
| C2_3 minus C0_3.own | +0.101599 [+0.069472, +0.145944] |
| C2_3 minus adapter_only_3.own | +0.014172 [+0.000046, +0.028739] |
| A4.cue minus masked | +0.000077 [-0.000193, +0.000346] |
| A4.cue minus cue_sibling | -0.000428 [-0.000631, -0.000218] |
| A6_restricted.cue minus masked | -0.093231 [-0.114858, -0.071177] |
| A6_restricted.cue minus cue_sibling | -0.222392 [-0.256996, -0.190023] |
| C2_3.cue minus masked | +0.236702 [+0.163831, +0.325523] |
| C2_3.cue minus cue_sibling | -0.022971 [-0.040841, -0.005069] |

### Control

| Arm | Own | Common | Masked | Random | FIFO | Cue | Wrong sibling cue | Best pair in hindsight | Cue hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 | 0.792555 | 0.792555 | 0.791066 | 0.792569 | 0.792610 | 0.792370 | 0.792370 | 0.790372 | 0.729167 |
| A6_restricted | 0.908770 | 0.908770 | 0.833295 | 0.870283 | 0.852589 | 0.873635 | 0.873635 | 0.676587 | 0.729167 |
| C0_3 | 0.792590 | 0.792555 | 0.791066 | 0.792569 | 0.792610 | 0.792370 | 0.792370 | 0.790372 | 0.763889 |
| C1_3 | 0.335555 | 0.313387 | 0.432942 | 0.307082 | 0.304844 | 0.325652 | 0.325652 | 0.263939 | 0.135417 |
| C2_3 | 0.304863 | 0.304506 | 0.438811 | 0.295133 | 0.297669 | 0.335022 | 0.335022 | 0.236369 | 0.152778 |
| adapter_only_3 | 0.304994 | 0.304994 | 0.413239 | 0.293739 | 0.295068 | 0.328662 | 0.328662 | 0.251219 | 0.729167 |

| Paired contrast | Mean [95% interval] |
|---|---:|
| C2_3 minus C1_3.own | -0.030692 [-0.053641, -0.011300] |
| C2_3 minus C1_3.common | -0.008881 [-0.042201, +0.023007] |
| C2_3 minus C1_3.common_penalty | -0.014750 [-0.045495, +0.016345] |
| C2_3 minus C1_3.cue_penalty | +0.003501 [-0.039201, +0.047568] |
| C1_3 minus C0_3.own | -0.457035 [-0.542285, -0.382784] |
| C2_3 minus C0_3.own | -0.487726 [-0.581735, -0.405230] |
| C2_3 minus adapter_only_3.own | -0.000131 [-0.013477, +0.013713] |
| A4.cue minus masked | +0.001304 [+0.000980, +0.001642] |
| A4.cue minus cue_sibling | +0.000000 [+0.000000, +0.000000] |
| A6_restricted.cue minus masked | +0.040340 [+0.010712, +0.071535] |
| A6_restricted.cue minus cue_sibling | +0.000000 [+0.000000, +0.000000] |
| C2_3.cue minus masked | -0.103789 [-0.179164, -0.034281] |
| C2_3.cue minus cue_sibling | +0.000000 [+0.000000, +0.000000] |

### Training costs per seed

| Arm | Reader updates | Selector updates | Recomputed pair forecasts | Median seconds |
|---|---:|---:|---:|---:|
| C0 | 0 | 1,350 | 0 | 99.40 |
| C1 | 1,350 | 1,350 | 10,624,176 | 94.43 |
| C2 | 1,350 | 1,350 | 10,624,176 | 94.53 |
| adapter_only | 1,350 | 0 | 0 | 4.27 |

The per-seed logs retain every round and hardware, runtime, input and checkpoint provenance. The control uses the same planned-action length at the earlier query. Deployment uses greedy retention. The machine-readable report also contains exact stochastic risk.

## v5c

The input projection preserves 71.50% of the squared differences between siblings' standardized marked observations before whitening. The output subspace preserves 94.99% of sibling target variation. Within-family target variation alone imposes MSE of 0.39130 for a common forecast and 0.01961 for a reader restricted to the output subspace even with ideal history. Both bounds condition on the observed source families and uniformly weighted siblings.

### Terminal

| Arm | Own | Common | Masked | Random | FIFO | Cue | Wrong sibling cue | Best pair in hindsight | Cue hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 | 0.561563 | 0.561563 | 0.561508 | 0.561472 | 0.561528 | 0.561404 | 0.561602 | 0.558831 | 0.006944 |
| A6_restricted | 0.648987 | 0.648987 | 0.617372 | 0.624381 | 0.643897 | 0.509117 | 0.772719 | 0.343022 | 0.006944 |
| C0_3 | 0.561531 | 0.561563 | 0.561508 | 0.561472 | 0.561528 | 0.561404 | 0.561602 | 0.558831 | 0.000000 |
| C1_3 | 0.567718 | 0.568151 | 0.565035 | 0.568202 | 0.568104 | 0.569217 | 0.568948 | 0.558525 | 0.229167 |
| C2_3 | 0.569338 | 0.569930 | 0.565586 | 0.570360 | 0.569935 | 0.573228 | 0.573076 | 0.557339 | 0.159722 |
| adapter_only_3 | 0.568986 | 0.568986 | 0.565123 | 0.569124 | 0.568725 | 0.571148 | 0.570553 | 0.557500 | 0.006944 |

| Paired contrast | Mean [95% interval] |
|---|---:|
| C2_3 minus C1_3.own | +0.001620 [+0.000697, +0.002516] |
| C2_3 minus C1_3.common | +0.001779 [+0.001113, +0.002474] |
| C2_3 minus C1_3.common_penalty | +0.001229 [+0.000584, +0.001869] |
| C2_3 minus C1_3.cue_penalty | +0.003461 [+0.002209, +0.004809] |
| C1_3 minus C0_3.own | +0.006187 [+0.003408, +0.009105] |
| C2_3 minus C0_3.own | +0.007807 [+0.004803, +0.011015] |
| C2_3 minus adapter_only_3.own | +0.000352 [-0.000278, +0.000970] |
| A4.cue minus masked | -0.000104 [-0.000389, +0.000192] |
| A4.cue minus cue_sibling | -0.000198 [-0.000341, -0.000056] |
| A6_restricted.cue minus masked | -0.108255 [-0.134164, -0.083022] |
| A6_restricted.cue minus cue_sibling | -0.263603 [-0.306970, -0.221777] |
| C2_3.cue minus masked | +0.007643 [+0.004662, +0.010745] |
| C2_3.cue minus cue_sibling | +0.000152 [-0.001019, +0.001306] |

### Control

| Arm | Own | Common | Masked | Random | FIFO | Cue | Wrong sibling cue | Best pair in hindsight | Cue hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A4 | 0.760539 | 0.760539 | 0.760177 | 0.760599 | 0.760588 | 0.760658 | 0.760658 | 0.757929 | 0.020833 |
| A6_restricted | 0.825954 | 0.825954 | 0.798639 | 0.821588 | 0.819998 | 0.815882 | 0.815882 | 0.741324 | 0.020833 |
| C0_3 | 0.760614 | 0.760539 | 0.760177 | 0.760599 | 0.760588 | 0.760658 | 0.760658 | 0.757929 | 0.013889 |
| C1_3 | 0.629572 | 0.628685 | 0.639234 | 0.629810 | 0.630830 | 0.634728 | 0.634728 | 0.606363 | 0.437500 |
| C2_3 | 0.631882 | 0.628513 | 0.640598 | 0.632160 | 0.633328 | 0.640414 | 0.640414 | 0.600004 | 0.319444 |
| adapter_only_3 | 0.629299 | 0.629299 | 0.641531 | 0.630548 | 0.631602 | 0.637894 | 0.637894 | 0.602286 | 0.020833 |

| Paired contrast | Mean [95% interval] |
|---|---:|
| C2_3 minus C1_3.own | +0.002310 [-0.000545, +0.005251] |
| C2_3 minus C1_3.common | -0.000172 [-0.003463, +0.003122] |
| C2_3 minus C1_3.common_penalty | -0.001537 [-0.005081, +0.002111] |
| C2_3 minus C1_3.cue_penalty | +0.004321 [-0.000643, +0.010101] |
| C1_3 minus C0_3.own | -0.131043 [-0.161675, -0.101746] |
| C2_3 minus C0_3.own | -0.128732 [-0.160250, -0.098622] |
| C2_3 minus adapter_only_3.own | +0.002583 [-0.000683, +0.006003] |
| A4.cue minus masked | +0.000481 [+0.000046, +0.000947] |
| A4.cue minus cue_sibling | +0.000000 [+0.000000, +0.000000] |
| A6_restricted.cue minus masked | +0.017243 [-0.005118, +0.038773] |
| A6_restricted.cue minus cue_sibling | +0.000000 [+0.000000, +0.000000] |
| C2_3.cue minus masked | -0.000185 [-0.011824, +0.012435] |
| C2_3.cue minus cue_sibling | +0.000000 [+0.000000, +0.000000] |

### Training costs per seed

| Arm | Reader updates | Selector updates | Recomputed pair forecasts | Median seconds |
|---|---:|---:|---:|---:|
| C0 | 0 | 1,350 | 0 | 99.46 |
| C1 | 1,350 | 1,350 | 10,624,176 | 94.75 |
| C2 | 1,350 | 1,350 | 10,624,176 | 94.59 |
| adapter_only | 1,350 | 0 | 0 | 4.28 |

The per-seed logs retain every round and hardware, runtime, input and checkpoint provenance. The control uses the same planned-action length at the earlier query. Deployment uses greedy retention. The machine-readable report also contains exact stochastic risk.

