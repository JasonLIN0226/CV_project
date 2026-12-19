# B6 · Execution record

[Prespecified development comparison](protocol.md) · [Slurm entry point](../../torch/acquisition_delay.sbatch)

Each row in the training array fits **both objectives and all three schedules** on the same H200. Matching takes place within an array task. The two renderings occupy adjacent task IDs, clean first. The selector seed rotates only after all three world-model seeds. The development split is fixed. The first paired interim and diagonal interim reuse a subset of the final grid and cannot count as independent evidence.

| Task IDs | World model | Selector |
|---|---:|---:|
| 0–1 | 17 | 113 |
| 2–3 | 29 | 127 |
| 4–5 | 43 | 149 |
| 6–7 | 17 | 127 |
| 8–9 | 29 | 149 |
| 10–11 | 43 | 113 |
| 12–13 | 17 | 149 |
| 14–15 | 29 | 113 |
| 16–17 | 43 | 127 |

### Torch submission chain

| Stage | Array or job | Dependency |
|---|---|---|
| [Reprojection](../../scripts/prepare_data/acquisition_delay.py) | 26494046 | Existing archived replay and A6 training basis |
| Input and schedule tests | 26494245 | Reprojection completed |
| [Fitting](../../scripts/train_scorer/acquisition_delay.py) then [evaluation](../../scripts/evaluate/acquisition_delay.py) | 26494246 | Tests passed |
| Post-fit scorer and gradient tests | 26494388 | Synthetic episodes |
| [Expanded tests](../../tests/pusht/test_acquisition_delay.py) including paired controls | 26494716 | Synthetic episodes |
| [Family-paired summary](../../scripts/aggregate_results/acquisition_delay.py), one seed combination | 26494503 | 26494246 tasks 0–1 |
| Diagonal summary | 26494508 | 26494246 tasks 0–5 |
| Full summary | 26494509 | Entire 26494246 array |

Submission IDs describe the computation graph. A result requires the corresponding validated output. The training process rejects development files, display timestamps and privileged artifacts via its input guard. A separate post-fit process opens diagnostic metadata only after all six fits are complete. Epoch 30 always determines the main comparison.

### Evidence files

- Per rendering, `train_banks.json` and `validation_banks.json` hold archived replay checks, target identity, model input hashes and precomputation times. All four replays reconstruct original observed targets and squared norms exactly. Reprojected observations differ from the original by at most 0.00000358.
- Each `<world-model seed>_<selector seed>.json` contains final per-episode scores in `final`, column and panel names, mean curves for all 31 checkpoints in `learning`, all fit receipts, and the nine credit summaries per arm. The two panels are original and earlier display. Grouping uses the 32 family IDs in `families`.
- The scratch directory under `$BM_SCRATCH/reproduction/acquisition_delay_20261213/<rendering>/wm_<seed>/actor_<seed>` holds the per-epoch selector weights, immutable fit receipts, all-checkpoint per-episode forecasts in `epochs.npz` and per-episode native training diagnostics in `diagnostics.json`. SHA-256 checks bind these to each report.
- The summaries use `interim_1`, `interim_3` and `results` as filename stems. The Markdown reports show the principal comparisons. JSON includes all contrasts, seedwise differences, archival replication checks and resource accounting. The compressed CSV groups the local credit factors by seed and delay.

Each slot contains 128 latent coordinates, two action coordinates in float32 and one int64 index. Two slots cost 1,056 bytes in addition to the common recent window. With 329,985 selector parameters, every arm uses 1,350 matched updates totaling 110,094,291,763,200 linear-layer multiply-accumulates in the updates. Replay, encoding, table construction, gradient diagnostics and verification are outside this optimizer count. The schedule requires a controllable observation display during data generation. No closed-loop robot evaluation or fresh confirmation enters these comparisons.

### Exploratory diagnostic added after the first clean result

All three schedules retained a marked observation in every episode under mixed training for the first clean seed combination. A separate [count audit](../../scripts/aggregate_results/acquisition_delay_redundancy.py) asks whether the second slot also contains a display frame. It uses final score receipts and held-out display indices. It leaves training, deployment and the primary contrasts unchanged. The transition groups depend on both policies. Their contributions add to the observed error difference and have no causal interpretation.

The [first clean diagnostic](redundancy_clean_1.md) ran as 26495058. Jobs 26495059, 26495060 and 26495061 run after the corresponding paired summaries and produce `redundancy_1`, `redundancy_3` and `redundancy_9` as Markdown and JSON. The [tests](../../tests/pusht/test_acquisition_delay_redundancy.py) check the event counts against the original hit column and verify the additive contribution calculation.

### Interim reading for world-model seed 17 and selector seed 113

The [first paired summary](interim_1.md) reproduced every selected pair and terminal error from the earlier cold-start run on both renderings. On the primary distractor setting, increasing delay reduced mixed MSE relative to native training by 0.01535 (paired 95% interval for increasing minus native −0.02714 to −0.00442). The difference against shuffled training was −0.00504 (−0.01576 to +0.00492). The ordering criterion remains unmet at this interim stage.

The [exploratory count breakdown](redundancy_1.md) shows different patterns across renderings under mixed training. All three schedules retained a marked frame on every clean episode. Native and increasing training retained two marked frames on 90.6% and 5.2% respectively. Episodes changing from two marked frames to one contributed −0.04963 of the overall −0.04823 change in mixed MSE. With distractors, the two-frame rate instead rose from 55.2% to 65.6%. The 12 of 96 episodes in which native retained no display frame all recovered at least one. These episodes contributed −0.01102 of the overall −0.01535 change in mixed MSE. See the [transition contributions](redundancy_1.json). The remaining seed combinations must test whether either pattern persists.

### Complete nine-combination report

The [final analysis](verified.md) supersedes the interim readings. All 18 matching tasks, summary 26494509 and diagnostic 26495061 completed and passed the [independent score and interval checks](../../scripts/aggregate_results/check_pusht_panels_20261213.py). The [paired interaction analysis](interactions.md) was added after the original results were known.
