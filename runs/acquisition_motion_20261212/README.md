# Can a short-context Motion model learn to use historical frames?

**TL;DR** The learned policy lowered visual-feature error against every fixed rule using the same reader. Its gain over the original recent-only model was inconclusive. Decoded position error got worse. Most of the visual gain over masked memory came from information shared by both possible trajectories.

[Claim limits](manuscript.md) · [Development plan](protocol.md) · [Configuration](config.json) · [Sanitized packs](preprocessing.json) · [Results and seed breakdown](summary.json) · [Post hoc error decomposition](posthoc_decomposition.json)

The follow-ups found that [fixed-rule adapter training outperformed training on the current selector's contexts](C.md). [Attention and unfreezing the temporal model](extensions.md) both raised visual error in the tested configurations.

## Acquisition

All rows share four recent observations, actions, plans and the same frozen I-JEPA features. Reader training used ordinary individual futures, without marker locations, cue supervision, hidden state or paired differences. Family IDs set the split and pair the endpoint analysis. Training cannot open the original stream, the development pack, the old decoder or evaluation-only files. Raw MSE is measured on the reconstructed 5,120-D targets. The historical frozen position decoder and its original normalization appear only in the post-training diagnostic. No simulator action changed.

The evaluation uses 96 previously explored development families with two trajectories each. The 3 reader seeds are crossed with 3 selector seeds. Results average the +3 and +6 errors. Lower is better.

| Method | Raw I-JEPA MSE | Decoded position MSE | Both informative frames |
|---|---:|---:|---:|
| A0 recent only | 0.021650 | 0.035016 | — |
| A-empty additional training | 0.022073 | 0.035510 | — |
| A1 FIFO input replacement | 0.022422 | 0.035877 | 0% |
| Shared residual, memory masked | 0.022117 | 0.035604 | — |
| A2 uniform reservoir, exact | 0.022185 | 0.035873 | 3.21% |
| A3 FIFO | 0.022096 | 0.035626 | 0% |
| First and last eligible | 0.022092 | 0.035712 | 0% |
| Largest visual change | 0.022324 | 0.036148 | 20.31% |
| A4 learned, greedy | 0.021858 | 0.035998 | 6.25% |
| A4 learned, stochastic expectation | 0.021861 | 0.035948 | 5.89% |
| A4 slots with age-matched foreign content | 0.022194 | 0.035973 | — |
| A6 all historical observations | 0.022286 | 0.037652 | 100% |
| Privileged cue pair, diagnostic | 0.022595 | 0.036512 | 100% |

A2 through A4 and A6 use exactly the same frozen residual adapter. The visual-change rule evicts the frame closest to the mean recent representation at each overflow. A6 has a larger budget. The privileged row places the earliest and latest visible observations of the new motion segment into the two slots. All swapped slots retained their relative ages and count. Donors came from a different family with sufficient history. The intervals for swaps condition on the realized donor assignment.

| A4 minus comparator | Raw MSE difference, 95% interval, ×10⁻³ | Position difference, 95% interval, ×10⁻³ |
|---|---:|---:|
| A0 | +0.208 [−0.302, +0.707] | +0.982 [+0.325, +1.670] |
| A-empty | −0.215 [−0.408, −0.030] | +0.488 [+0.074, +0.904] |
| Masked shared reader | −0.259 [−0.336, −0.188] | +0.394 [+0.128, +0.678] |
| A2 uniform | −0.328 [−0.384, −0.272] | +0.126 [−0.111, +0.372] |
| A3 FIFO | −0.239 [−0.317, −0.165] | +0.372 [+0.033, +0.751] |
| First and last | −0.234 [−0.312, −0.160] | +0.286 [−0.049, +0.653] |
| Visual change | −0.466 [−0.586, −0.353] | −0.149 [−0.673, +0.361] |
| Content swap | −0.336 [−0.427, −0.252] | +0.025 [−0.317, +0.359] |
| A6 full history | −0.428 [−0.575, −0.283] | −1.653 [−2.421, −0.893] |

The paired percentile bootstrap resamples 96 families 20,000 times after averaging siblings and fixed seeds. These exploratory intervals describe the tested seeds and do not adjust for multiple comparisons. A4's content and selection gains on the primary visual target coexist with a loss against A0 on position. Even the diagnostic cue pair fails to improve position under the residual reader. This motivates examining the reader and target before assigning the failure to the selector.

Additional capacity on its own showed no reliable benefit. In units of 10⁻³, A-empty minus A0 was +0.422 [−0.005, +0.859] for raw MSE. Simply supplying history also gave inconclusive differences against A-empty, +0.113 [−0.068, +0.294] for A2 and +0.024 [−0.157, +0.203] for A3.

## Why can these scores disagree?

All 96 pairs have identical recent predictor inputs, including planned controls. Within one family, write prediction errors as $e_1,e_2$. Their average squared error splits exactly into

$$
\frac{\|e_1\|^2+\|e_2\|^2}{2}
=\left\|\frac{e_1+e_2}{2}\right\|^2+
 \left\|\frac{e_1-e_2}{2}\right\|^2.
$$

The first term measures error in the pair mean. The second measures error in the difference between trajectories. When both forecasts are identical, the second term is fixed by the observed targets. This identity also holds for MSE after dividing by output dimension. The following split is post hoc, with no refitting.

| A4 minus masked shared memory | Total, ×10⁻³ | Pair mean, ×10⁻³ | Pair difference, ×10⁻³ |
|---|---:|---:|---:|
| Raw I-JEPA MSE | −0.259 | −0.224 [−0.285, −0.166] | −0.035 [−0.062, −0.011] |
| Position MSE | +0.394 | +0.503 [+0.163, +0.888] | −0.109 [−0.262, +0.024] |

About 86% of the visual improvement is in the pair mean. The smaller improvement in resolving visual differences is measurable, while the corresponding improvement in resolving position differences is inconclusive. Position error rises primarily through worse estimates of the shared component. The pair mean includes common scene content and shared physics, so this decomposition alone cannot identify a specific nuisance feature.

Decoding the actual future features gives position MSE 0.000020. Projecting those same targets through the neutral output PCA and reconstructing them gives 0.000299. These diagnostics show that the readout can be accurate on the true targets even with the new basis. Whether the reader predicts the relevant directions is a separate issue.

### Does the historical input still contain motion information?

At the first and last informative frames the frozen historical decoder recovers the sign of horizontal displacement on 99.5% [98.4%, 100%] of raw observation pairs and 89.1% [84.4%, 93.2%] after projection into the new input representation and reconstruction. This uses annotated times and an externally trained readout exclusively after fitting. It establishes recoverability by this diagnostic, without establishing that the residual reader learned an equivalent computation.

With identical recent inputs and deterministic inference, different forecasts require different retained inputs. Under A4, the retained inputs (content, actions and ages) differ between siblings for just 31.5% [25.7%, 37.4%] of families averaged over the seeds. Times differ for 30.0% [24.3%, 35.8%]. Any informative frame survives in 22.5% of episodes and two survive in 6.25%. FIFO and endpoint coverage give identical sibling inputs in every family. The annotated pair makes them different in every family, yet the residual reader still forecasts poorly with these frames. Both retention and readout merit attention.

See the [input diagnostic](input_diagnostic.json) and [measurement code](../../scripts/evaluate/acquisition_motion_input_diagnostic.py) from Torch job 26368873.

## Variability and cost

| Reader seed | A0 raw | A-empty raw | A4, selector 17 | A4, selector 29 | A4, selector 43 |
|---|---:|---:|---:|---:|---:|
| 17 | 0.022187 | 0.021899 | 0.021867 | 0.021779 | 0.021849 |
| 29 | 0.020438 | 0.021323 | 0.021135 | 0.021131 | 0.021095 |
| 43 | 0.022325 | 0.022995 | 0.022647 | 0.022620 | 0.022596 |

Reader variation exceeds selector variation on these seeds. For the low-history diagnostic only 26 clocks from 11 families qualified. A4 was worse than A0 for reader 17 and better for readers 29 and 43. This subset is too small for a strong preservation claim.

- The recent predictor has 267,520 parameters. Each residual adapter has 245,216 and a selector has 10,439. Each stored slot uses 128 float32 components, two float32 action values and one int64 index, 528 bytes. The two-slot budget is 1,056 bytes in addition to the common recent window.
- Each reader fit uses 92,160 recent-only examples. Each adapter uses 92,160 examples with one shared base call per example. Each selector table scores 63,318 feasible terminal pairs from 256 cached base forecasts. Each of the three actors per reader makes 200 updates, integrating 457,310 reachable decisions per epoch. There are no teacher calls or new simulator interactions.
- The L40S allocation for all fits took 89 seconds. Recent fitting took 12.2 s on the first seed including initialization and 1.9 s each thereafter. Both adapters together took 6.4–6.7 s per reader, and each selector took 3.4–3.5 s. CPU scoring took 47 seconds including startup. At batch size one, median CPU query latency was 0.075–0.080 ms for A0 and 0.217–0.226 ms with the residual reader. The greedy selector required 3.42–3.52 ms for an entire 20-overflow episode. Latencies exclude I-JEPA feature extraction.
- Per-reader logs are [17](reader_17.json), [29](reader_29.json) and [43](reader_43.json). Episode outcomes are in the matching outcomes files. The study used Torch jobs 26367429 for preparation, 26367498 for four successful checks, 26367525 for fitting, 26367581 for scoring and 26368243 for decomposition. Throwaway CPU timing job 26368008 used distinct seeds and no development scores.

## Reproduction

Use [the Torch launcher](../../torch/acquisition_motion_submit.sh) from a synchronized checkout and an empty run directory. [Preprocessing](../../scripts/prepare_data/acquisition_motion.py), [training](../../scripts/train_scorer/acquisition_motion.py), [evaluation](../../scripts/evaluate/acquisition_motion.py) and [post hoc analysis](../../scripts/evaluate/acquisition_motion_audit.py) are separate processes. Full model checkpoints and input packs are in the Torch scratch tree under reproduction/acquisition_motion_20261212. Archived registered splits remain untouched.

The follow-ups have separate plans for [C reader adaptation](protocol_c.md) and [A5 and A7](protocol_extensions.md).
