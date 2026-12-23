# PushT · Does full history still lose after training at every query?

[Paired results](results.md) · [Design](protocol.md) · [Execution](execution.md) · [Data](summary.json)

222 of 222 required stages verified. Tables here show only three-seed results. We omit the selector’s comparison with itself.

## Timing control

Lower is better. Mixed MSE gives half the weight to the last query and half to the earlier mean. We refit the retention policy for each frozen world model. The original and all-time arms use the same episodes, input and output projections, number of training examples and update counts. Full history sees all eligible older frames. Our policy can keep two. Both also see four recent frames.

| Rendering | World model training | Full history | Our selector | Ours − full, 95% CI |
|---|---|---:|---:|---:|
| Clean | Final only | 0.69077 | 0.63808 | -0.05269 [-0.06792, -0.03779] |
| Clean | All times, 50/50 | 0.32865 | 0.39275 | +0.06410 [+0.04419, +0.08340] |
| Distractors | Final only | 0.68628 | 0.65587 | -0.03041 [-0.04665, -0.01375] |
| Distractors | All times, 50/50 | 0.50578 | 0.51868 | +0.01291 [+0.01130, +0.01464] |

With final-only world-model training the entire advantage came from earlier queries. Training both the recent model and its history adapter at every query reverses that advantage. The same reversal appears with the original policy held fixed, with the CPU replica of final-only training, with uniform query weighting and with an output projection fit on all training times.

The following differences are our MSE minus full-history MSE. Each interval pairs the same episodes and seeds.

| Rendering | World model training | Earlier queries, 95% CI | Last query, 95% CI |
|---|---|---:|---:|
| Clean | Final only | -0.15180 [-0.16728, -0.13583] | +0.04642 [+0.02184, +0.06918] |
| Clean | All times, 50/50 | +0.00542 [+0.00334, +0.00746] | +0.12279 [+0.08462, +0.15972] |
| Distractors | Final only | -0.07700 [-0.09315, -0.06054] | +0.01619 [-0.00796, +0.04120] |
| Distractors | All times, 50/50 | +0.01830 [+0.01561, +0.02109] | +0.00751 [+0.00557, +0.00936] |

### Which training change reversed the ranking?

We held the original selector and the frames it kept fixed. We changed when the recent-frame predictor and its history adapter were trained, fitting each adapter against its own frozen predictor. Training the history adapter at every query was sufficient to reverse the ranking in both renderings. Changing the recent-frame predictor alone left the point estimates in favor of two frames, with an inconclusive clean result. These are post-hoc checks with the original selector, so its scores differ from the refits above.

| Recent training | History training | Clean, fixed selector − full | Distractors, fixed selector − full |
|---|---|---:|---:|
| Final | Final | -0.04847 [-0.06441, -0.03319] | -0.03072 [-0.04814, -0.01277] |
| Final | All times | +0.21246 [+0.18091, +0.24600] | +0.07282 [+0.06176, +0.08474] |
| All times | Final | -0.01737 [-0.03892, +0.00101] | -0.05510 [-0.08183, -0.02849] |
| All times | All times | +0.07073 [+0.04971, +0.09123] | +0.01664 [+0.01452, +0.01897] |

## Is the two-frame budget the limiting factor?

The hindsight path oracle jointly minimizes the mixed loss over every irreversible deletion sequence, using the observed futures. It bounds the performance of any policy constrained to supply two actual frames to the same frozen model. The reset oracle can even reuse discarded frames. These are diagnostic bounds.

| Rendering | World model saw | Full history | Best path | Best reset | Retrained selector |
|---|---|---:|---:|---:|---:|
| Clean | Full prefixes | 0.32865 | 0.37744 | 0.37662 | 0.39275 |
| Clean | Full prefixes and pairs | 0.36163 | 0.35146 | 0.34966 | 0.36678 |
| Distractors | Full prefixes | 0.50578 | 0.51482 | 0.51270 | 0.51868 |
| Distractors | Full prefixes and pairs | 0.50529 | 0.50078 | 0.49598 | 0.50686 |

For the 50/50 model trained on full prefixes alone, even the reset oracle loses on these episodes. Giving the model two-frame inputs during training creates room for an oracle to beat full history. Our selector still trails full history on both renderings. The oracle knows outcomes that are unavailable at deployment.

### Does using two frames help compared with masking the archive?

We disable the archive in the same frozen model and keep the four recent frames. Negative differences favor our selector. The result on distractors changes sign when the world model also learns from randomly sampled pairs.

| Rendering | World model saw | Masked | Our selector | Ours − masked, 95% CI |
|---|---|---:|---:|---:|
| Clean | Full prefixes | 0.40492 | 0.39275 | -0.01217 [-0.01601, -0.00864] |
| Clean | Full prefixes and pairs | 0.39719 | 0.36678 | -0.03041 [-0.04184, -0.01989] |
| Distractors | Full prefixes | 0.51560 | 0.51868 | +0.00308 [+0.00217, +0.00397] |
| Distractors | Full prefixes and pairs | 0.51205 | 0.50686 | -0.00519 [-0.00656, -0.00377] |

## What changes when the forecast target changes?

A common supervised start has already seen observed-future labels. The random start isolates the target more cleanly. Positive differences favor the imitation target. This is a controlled output-imitation adaptation of Learning-to-Memorize.

| Rendering | Start | Observed future | Full-forecast imitation | Observed − imitation, 95% CI |
|---|---|---:|---:|---:|
| Clean | Supervised | 0.39275 | 0.39332 | -0.00056 [-0.00309, +0.00161] |
| Clean | Random | 0.39810 | 0.39304 | +0.00506 [+0.00287, +0.00751] |
| Clean | Mixed supervised | 0.39353 | 0.39155 | +0.00199 [-0.00021, +0.00425] |
| Distractors | Supervised | 0.51868 | 0.51855 | +0.00013 [-0.00021, +0.00047] |
| Distractors | Random | 0.51907 | 0.51901 | +0.00006 [-0.00017, +0.00030] |
| Distractors | Mixed supervised | 0.51832 | 0.51844 | -0.00012 [-0.00036, +0.00011] |

## Baselines on the same all-time world model

Each difference subtracts that row’s MSE from our primary selector’s MSE. Negative values favor our selector. Lower absolute MSE is better.

| Method | Clean | Ours − row, 95% CI | Distractors | Ours − row, 95% CI |
|---|---:|---:|---:|---:|
| Our selector | 0.39275 | — | 0.51868 | — |
| Full-forecast imitation | 0.39332 | -0.00056 [-0.00309, +0.00161] | 0.51855 | +0.00013 [-0.00021, +0.00047] |
| Continued supervision | 0.39845 | -0.00570 [-0.00854, -0.00297] | 0.51892 | -0.00024 [-0.00066, +0.00017] |
| Sampled policy gradient | 0.39323 | -0.00048 [-0.00343, +0.00233] | 0.51877 | -0.00009 [-0.00047, +0.00030] |
| PaFu-KV write once | 0.40758 | -0.01483 [-0.01864, -0.01120] | 0.52292 | -0.00424 [-0.00513, -0.00346] |
| PaFu-KV rescore | 0.40558 | -0.01283 [-0.01650, -0.00925] | 0.52266 | -0.00398 [-0.00483, -0.00324] |
| PaFu-KV write once, all-time auxiliary | 0.40756 | -0.01481 [-0.01863, -0.01118] | 0.52296 | -0.00428 [-0.00518, -0.00350] |
| PaFu-KV rescore, all-time auxiliary | 0.40756 | -0.01481 [-0.01860, -0.01120] | 0.52218 | -0.00350 [-0.00420, -0.00285] |
| SPACE with reservoir continuation | 0.40602 | -0.01326 [-0.01759, -0.00941] | 0.52130 | -0.00262 [-0.00319, -0.00213] |
| SPACE with last command | 0.40579 | -0.01304 [-0.01725, -0.00925] | 0.52133 | -0.00265 [-0.00321, -0.00216] |
| FrameMorrow online, I-JEPA | 0.40713 | -0.01437 [-0.01964, -0.00995] | 0.52200 | -0.00332 [-0.00404, -0.00265] |
| FrameMorrow online, DINOv2 | 0.40733 | -0.01458 [-0.01934, -0.01045] | 0.52213 | -0.00345 [-0.00423, -0.00274] |
| WEAVER sparse | 0.40667 | -0.01391 [-0.01896, -0.00967] | 0.52209 | -0.00341 [-0.00405, -0.00282] |
| FIFO | 0.40649 | -0.01374 [-0.01855, -0.00965] | 0.52206 | -0.00337 [-0.00404, -0.00278] |
| Uniform reservoir | 0.40663 | -0.01388 [-0.01864, -0.00983] | 0.52136 | -0.00268 [-0.00324, -0.00219] |
| Masked archive | 0.40492 | -0.01217 [-0.01601, -0.00864] | 0.51560 | +0.00308 [+0.00217, +0.00397] |
| Recent frames only | 0.41315 | -0.02040 [-0.02423, -0.01663] | 0.53669 | -0.01801 [-0.02040, -0.01561] |
| Separately trained empty archive | 0.39626 | -0.00351 [-0.00757, +0.00035] | 0.51034 | +0.00834 [+0.00680, +0.00992] |
| Full history | 0.32865 | +0.06410 [+0.04419, +0.08340] | 0.50578 | +0.01291 [+0.01130, +0.01464] |
| Another episode’s full history | 0.46196 | -0.06921 [-0.10029, -0.04036] | 0.50901 | +0.00967 [+0.00819, +0.01121] |
| Compress to Remember, recurrent | 0.39987 | -0.00712 [-0.01111, -0.00328] | 0.50751 | +0.01117 [+0.00975, +0.01266] |
| Compress to Remember, full prefix | 0.33542 | +0.05733 [+0.04015, +0.07459] | 0.50496 | +0.01372 [+0.01224, +0.01530] |
| FrameMorrow full prefix, I-JEPA | 0.40746 | -0.01471 [-0.02026, -0.01012] | 0.52172 | -0.00304 [-0.00362, -0.00250] |
| FrameMorrow full prefix, DINOv2 | 0.40792 | -0.01517 [-0.02033, -0.01073] | 0.52165 | -0.00297 [-0.00372, -0.00227] |

SPACE uses a utility bank. Online FrameMorrow keeps larger descriptors. Full-prefix methods can revisit old frames. Compress to Remember combines information into synthetic tokens. Only the matched router comparison isolates the supervision target.

All results are adapted forecast comparisons on 32 development families with three siblings and three paired seeds. The 95% intervals resample families and condition on the fits. They are unadjusted for multiple contrasts. This experiment does not evaluate executed robot actions.

## Why do the fresh final-only results differ slightly from the archive?

Five archived pair tables were made on a different GPU and PyTorch version. Regenerating them on the paired hardware changed individual forecast costs by at most 1.4e-06. Normalizing nearly tied costs can amplify tiny differences before the supervised warm start. The largest change in an initial deletion probability was 0.054. Replaying the archived costs restored the exact original supervised pools and probability labels for all six fits. Both versions of the selector show the timing reversal.
