# Native stride acquisition on the frozen LeWM predictor

**TL;DR** Acquisition over A0 and A-empty (inconclusive) · Selection over all tested bounded rules (inconclusive) · Correct content over masking and swapping (inconclusive) · Ordinary-step preservation within 5% (passed).

[Plan](acquisition_plan.md) · [Configuration](native_config.json) · [Native model check](README.md) · [Per-seed results](native_results.json) · [Episode outcomes](native_outcomes.npz)

The primary comparison includes every v5b development family. Each archive receives only every fifth observation. All scored errors are MSE in LeWM’s unchanged 192-dimensional projection. The ordinary block ends at the query and the terminal block ends five controls later. A0 is the untouched public predictor. A-empty has the same residual capacity and updates as the shared history adapter. All history rules use that one adapter per reader seed. The two-slot limit also applies to age-matched content swaps.

| Arm | Terminal | Ordinary | A4 greedy minus arm, terminal 95% interval |
|---|---:|---:|---:|
| A0 frozen | 0.038391 | 0.005544 | -0.020482 [-0.025914, -0.015394] |
| A-empty | 0.018091 | 0.002921 | -0.000181 [-0.000607, +0.000253] |
| Shared adapter masked | 0.017880 | 0.002765 | +0.000030 [-0.000104, +0.000160] |
| A2 uniform | 0.017882 | 0.002786 | +0.000028 [-0.000041, +0.000097] |
| A3 FIFO | 0.017924 | 0.002752 | -0.000014 [-0.000079, +0.000048] |
| Endpoints | 0.017882 | 0.002762 | +0.000028 [-0.000051, +0.000115] |
| Largest visual change | 0.017883 | 0.002815 | +0.000027 [-0.000120, +0.000174] |
| A4 greedy | 0.017910 | 0.002773 | — |
| A4 stochastic | 0.017905 | 0.002772 | +0.000004 [-0.000001, +0.000010] |
| A4 age-matched swap | 0.018185 | 0.002924 | -0.000275 [-0.000442, -0.000107] |
| Larger full archive | 0.017844 | 0.002783 | +0.000066 [-0.000037, +0.000166] |

A4 ordinary risk minus 1.05 times A0 is -0.003048 [-0.003417, -0.002663]. Additional training without history gives A-empty minus A0 -0.020300 [-0.025784, -0.015139] at the terminal clock. Uniform minus A-empty is -0.000209 [-0.000643, +0.000234] and FIFO minus A-empty -0.000167 [-0.000600, +0.000275].

All paired 95% percentile intervals use 20,000 resamples of physical families after averaging their three siblings and nine crossed seed combinations. They condition on these seeds, and on the chosen donors for swaps. Unavailable swap episode-seed combinations numbered 0 at the terminal clock and 0 at the ordinary clock. Policy checks compare greedy deployment to hard dynamic programming.

## Diagnostic breakdown

At the native observation cadence, 18 families have distinguishable sibling histories and 14 do not. The following strata describe the mechanism and have no effect on the primary analysis.

| Earlier native histories | Families | A0 | A4 | A4 − A0 |
|---|---:|---:|---:|---:|
| Distinguishable | 18 | 0.039842 | 0.019012 | -0.020830 [-0.028389, -0.013971] |
| Identical | 14 | 0.036526 | 0.016492 | -0.020034 [-0.028195, -0.012331] |

An exact decomposition of the three sibling errors assigns the A4 versus A0 difference to error in the family mean -0.020473 [-0.025906, -0.015383] and error in the centered sibling differences -0.000009 [-0.000018, -0.000002]. A gain in the first component alone cannot show recovery of the hidden physical difference.

## Costs and limits

Training and development preprocessing used jobs 26370435 and 26370438, with 35,427 training frame encodings and 1,173 validation frame encodings. The frozen base made 5,760 training and 192 validation forecasts. No teacher calls, simulator interactions, full-rate writes or predictor updates occurred. The two slots occupy 1,552 bytes beyond the common recent window. The shared command conversion uses 32 bytes of dynamic state.

Each adapter has 271,008 parameters and took 4,080 updates. Each selector has 13,447 parameters and took 600 updates. The terminal cost table required 21,840 pair forecasts per reader, reused by the three selectors. Evaluation used 21,969 adapter examples excluding timing calls.

| Reader | Both adapters (s) | Table (s) | Three selectors (s) | Adapter (ms) | Selector per episode (ms) |
|---|---:|---:|---:|---:|---:|
| [17](native_fit_17.json) | 29.04 | 0.07 | 8.39 | 0.100 | 0.797 |
| [29](native_fit_29.json) | 19.88 | 0.01 | 8.26 | 0.099 | 0.773 |
| [43](native_fit_43.json) | 19.89 | 0.01 | 8.28 | 0.107 | 0.812 |

Fit job 26370679 used NVIDIA RTX PRO 6000 Blackwell Server Edition. Scoring job 26370680 ran on CPU. Latency excludes native frame encoding and the untouched base predictor. Each measure uses 50 samples after five warmups. These outcomes address development forecast risk only. There is no test evaluation, physical success estimate, or claim of transfer to v5c, which failed its ordinary-step preflight.
