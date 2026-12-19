# Does the reader learn to exploit informative frames?

**Privileged diagnostic on the existing development families.** No selector is evaluated. The correct pair is supplied from the known cue timestamps. The primary gain is masked MSE minus correct-pair MSE, so positive values favor cue use. Forecast scores average +6 and +12 over all 5,120 standardized coordinates. Both variants share physical families.

[Protocol and limits](protocol.md) · [Seed means, raw scores, family effects and interaction estimates](summary.json)

## Primary gain and sibling substitution

Swapped minus correct is the penalty for replacing the retained pair with another sibling's two frames at the very same timestamps. A positive penalty alone does not establish benefit over empty memory.

| Representation / exposure / regime | Clean gain [95% interval] | Distractor gain | Clean swap penalty | Distractor swap penalty |
|---|---:|---:|---:|---:|
| ordinary / random / residual | +0.000071 [-0.000188, +0.000323] | +0.000065 [-0.000108, +0.000263] | +0.000661 [+0.000488, +0.000844] | +0.000219 [+0.000075, +0.000364] |
| ordinary / random / integrated | +0.077177 [+0.043630, +0.109294] | +0.044027 [+0.007769, +0.074482] | +0.222456 [+0.165456, +0.282385] | +0.147675 [+0.105148, +0.192565] |
| ordinary / cue / residual | +0.128323 [+0.084185, +0.170308] | +0.064940 [+0.020948, +0.107517] | +0.529454 [+0.448304, +0.612917] | +0.372830 [+0.287099, +0.464873] |
| ordinary / cue / integrated | +0.186139 [+0.139856, +0.229123] | +0.126523 [+0.078455, +0.173433] | +0.603654 [+0.516528, +0.690639] | +0.485567 [+0.396618, +0.578490] |
| paired / random / residual | -0.000256 [-0.000554, +0.000041] | +0.000026 [-0.000284, +0.000316] | +0.000320 [+0.000121, +0.000519] | +0.000168 [+0.000066, +0.000270] |
| paired / random / integrated | +0.023056 [+0.013518, +0.032970] | +0.003924 [+0.002719, +0.005081] | +0.048395 [+0.031402, +0.066860] | +0.004938 [+0.003439, +0.006382] |
| paired / cue / residual | +0.108421 [+0.065072, +0.150661] | +0.033560 [+0.000339, +0.064736] | +0.405634 [+0.321069, +0.495914] | +0.171157 [+0.104959, +0.245334] |
| paired / cue / integrated | +0.172704 [+0.123015, +0.221563] | +0.133599 [+0.087926, +0.178127] | +0.536636 [+0.439534, +0.635134] | +0.434216 [+0.338752, +0.531790] |

## Factor effects on gain

Positive means that the level-1 condition increased the gain. The three changes are paired minus ordinary preprocessing, correct-cue minus random intervention, and integrated minus residual regime. Main effects average equally across other cells. Interactions measure changes in those differences. Rows with named conditioning levels hold those levels fixed.

| Factor or interaction | Clean [95% interval] | Distractors [95% interval] |
|---|---:|---:|
| paired basis | -0.021946 [-0.035570, -0.008950] | -0.016112 [-0.032627, +0.000167] |
| explicit pair | +0.123885 [+0.088310, +0.158034] | +0.077645 [+0.045874, +0.109226] |
| integrated regime | +0.055629 [+0.040215, +0.070964] | +0.052371 [+0.034281, +0.070433] |
| paired basis × explicit pair | +0.010555 [-0.020985, +0.040662] | +0.007920 [-0.020970, +0.033113] |
| paired basis × integrated regime | -0.023664 [-0.039104, -0.007621] | -0.000805 [-0.015700, +0.016323] |
| explicit pair × integrated regime | +0.010840 [-0.016412, +0.041141] | +0.056881 [+0.030510, +0.085451] |
| paired basis × explicit pair × integrated regime | +0.060261 [+0.020902, +0.098271] | +0.078519 [+0.026777, +0.127615] |
| paired basis given random, residual | -0.000327 [-0.000707, +0.000074] | -0.000039 [-0.000371, +0.000273] |
| paired basis given random, integrated | -0.054121 [-0.080666, -0.027151] | -0.040104 [-0.070120, -0.004463] |
| paired basis given cue, residual | -0.019902 [-0.051207, +0.010498] | -0.031379 [-0.061814, -0.002799] |
| paired basis given cue, integrated | -0.013435 [-0.038598, +0.010847] | +0.007075 [-0.021973, +0.032934] |
| explicit pair given ordinary, residual | +0.128252 [+0.084132, +0.170187] | +0.064875 [+0.020895, +0.107445] |
| explicit pair given ordinary, integrated | +0.108962 [+0.073486, +0.141512] | +0.082496 [+0.046801, +0.118439] |
| explicit pair given paired, residual | +0.108677 [+0.065334, +0.150923] | +0.033535 [+0.000409, +0.064674] |
| explicit pair given paired, integrated | +0.149648 [+0.103800, +0.195585] | +0.129675 [+0.084545, +0.173800] |
| integrated regime given ordinary, random | +0.077106 [+0.043553, +0.109265] | +0.043962 [+0.007749, +0.074306] |
| integrated regime given ordinary, cue | +0.057816 [+0.036125, +0.080560] | +0.061584 [+0.032661, +0.090735] |
| integrated regime given paired, random | +0.023312 [+0.013797, +0.033187] | +0.003898 [+0.002656, +0.005091] |
| integrated regime given paired, cue | +0.064282 [+0.036912, +0.091857] | +0.100038 [+0.068737, +0.132265] |

## v5b

| Representation / exposure / regime | Masked | Correct | Wrong sibling | Other family | FIFO | Correct-pair identification |
|---|---:|---:|---:|---:|---:|---:|
| ordinary / random / residual | 0.614578 | 0.614508 | 0.615169 | 0.614740 | 0.614552 | 0.333333 |
| ordinary / random / integrated | 0.602851 | 0.525674 | 0.748130 | 0.633200 | 0.601369 | 0.545139 |
| ordinary / cue / residual | 0.610946 | 0.482624 | 1.012078 | 0.642994 | 0.611376 | 0.788194 |
| ordinary / cue / integrated | 0.603688 | 0.417549 | 1.021203 | 0.638804 | 0.602389 | 0.857639 |
| paired / random / residual | 0.622178 | 0.622434 | 0.622754 | 0.622505 | 0.622303 | 0.333333 |
| paired / random / integrated | 0.618524 | 0.595468 | 0.643863 | 0.623726 | 0.616895 | 0.378472 |
| paired / cue / residual | 0.619998 | 0.511576 | 0.917211 | 0.626520 | 0.619804 | 0.645833 |
| paired / cue / integrated | 0.618691 | 0.445987 | 0.982623 | 0.644990 | 0.616253 | 0.756944 |

Training pairs or singletons contained at least one marked frame on 7.44% of all draws in the ordinary sampling arm and 29.47% in the explicit arm. The maximum scale ratio deviation from one was 3.55e-05. After converting scales, the maximum absolute discrepancy in target coordinates was 9.54e-07.

### Incremental phase costs per seed

The first two rows represent recent-only pretraining, shared between both residual exposure conditions under each projection. Each recent model is then run once on 2,880 examples to cache its predictions. Timings are CPU medians across seeds.

| Phase | Trainable parameters | Updates | Predictions | Seconds |
|---|---:|---:|---:|---:|
| ordinary | 336,896 | 2,700 | 172,800 | 13.75 |
| paired | 336,896 | 2,700 | 172,800 | 4.79 |
| ordinary / random / residual | 567,552 | 2,700 | 172,800 | 8.77 |
| ordinary / random / integrated | 2,053,376 | 2,700 | 172,800 | 15.37 |
| ordinary / cue / residual | 567,552 | 2,700 | 172,800 | 8.78 |
| ordinary / cue / integrated | 2,053,376 | 2,700 | 172,800 | 15.52 |
| paired / random / residual | 567,552 | 2,700 | 172,800 | 8.95 |
| paired / random / integrated | 2,053,376 | 2,700 | 172,800 | 15.44 |
| paired / cue / residual | 567,552 | 2,700 | 172,800 | 8.82 |
| paired / cue / integrated | 2,053,376 | 2,700 | 172,800 | 15.52 |

## v5c

| Representation / exposure / regime | Masked | Correct | Wrong sibling | Other family | FIFO | Correct-pair identification |
|---|---:|---:|---:|---:|---:|---:|
| ordinary / random / residual | 0.561996 | 0.561931 | 0.562150 | 0.562116 | 0.561982 | 0.333333 |
| ordinary / random / integrated | 0.557181 | 0.513153 | 0.660828 | 0.583021 | 0.556621 | 0.475694 |
| ordinary / cue / residual | 0.559629 | 0.494689 | 0.867519 | 0.585783 | 0.561894 | 0.628472 |
| ordinary / cue / integrated | 0.558494 | 0.431970 | 0.917538 | 0.613107 | 0.558505 | 0.729167 |
| paired / random / residual | 0.572397 | 0.572371 | 0.572540 | 0.572667 | 0.572349 | 0.333333 |
| paired / random / integrated | 0.566796 | 0.562873 | 0.567810 | 0.568403 | 0.565355 | 0.336806 |
| paired / cue / residual | 0.571341 | 0.537780 | 0.708937 | 0.581139 | 0.570757 | 0.489583 |
| paired / cue / integrated | 0.567314 | 0.433715 | 0.867931 | 0.597609 | 0.565528 | 0.690972 |

Training pairs or singletons contained at least one marked frame on 7.44% of all draws in the ordinary sampling arm and 29.47% in the explicit arm. The maximum scale ratio deviation from one was 3.58e-05. After converting scales, the maximum absolute discrepancy in target coordinates was 9.54e-07.

### Incremental phase costs per seed

The first two rows represent recent-only pretraining, shared between both residual exposure conditions under each projection. Each recent model is then run once on 2,880 examples to cache its predictions. Timings are CPU medians across seeds.

| Phase | Trainable parameters | Updates | Predictions | Seconds |
|---|---:|---:|---:|---:|
| ordinary | 336,896 | 2,700 | 172,800 | 12.78 |
| paired | 336,896 | 2,700 | 172,800 | 4.67 |
| ordinary / random / residual | 567,552 | 2,700 | 172,800 | 9.10 |
| ordinary / random / integrated | 2,053,376 | 2,700 | 172,800 | 16.19 |
| ordinary / cue / residual | 567,552 | 2,700 | 172,800 | 8.62 |
| ordinary / cue / integrated | 2,053,376 | 2,700 | 172,800 | 15.40 |
| paired / random / residual | 567,552 | 2,700 | 172,800 | 8.91 |
| paired / random / integrated | 2,053,376 | 2,700 | 172,800 | 15.63 |
| paired / cue / residual | 567,552 | 2,700 | 172,800 | 9.12 |
| paired / cue / integrated | 2,053,376 | 2,700 | 172,800 | 15.27 |

Reported 95% percentile intervals use 20,000 paired resamples of 32 families. All three siblings and all three fixed reader seeds stay paired. Inconclusive intervals include zero. Comparisons are exploratory and have no multiplicity correction. The historical and ordinary projections differ in both input and output construction. Training regimes differ in network design, stage count, capacity and regularization. No closed-loop success, selector quality or confirmation outcome follows from this experiment.
