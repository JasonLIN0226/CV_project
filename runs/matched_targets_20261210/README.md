# Does the supervision target change which frames a world model keeps?

Arm A scores a bounded-memory forecast against the observed future. Arm B scores the same forecast against that reader’s prediction from all eligible history frames. Both arms deploy the same greedy two-frame selector for each task. Every test error measures distance to the observed future.

Changing the target left Motion forecast accuracy nearly unchanged. On PushT, imitation had lower mean +12 error on both variants, and both paired intervals included zero. The clearest difference was in the memories themselves. The two policies chose the same pair 91.4% of the time on Motion, 2.4% on PushT with distractors and 0.35% on PushT without distractors.

## Motion v2 on check2

| Forecast or selector | Position MSE +3 | Position MSE +6 | Mean MSE | Both cue frames kept |
|---|---:|---:|---:|---:|
| A · observed-future training | 0.006226 | 0.006811 | **0.006518** | 96.1% |
| B · full-history imitation | 0.006167 | 0.006761 | **0.006464** | 94.6% |
| PaFu-KV · write-once, same fit scenes | 0.010016 | 0.011576 | **0.010796** | 25.4% |
| Full-history forecast | 0.005951 | 0.006526 | **0.006238** | All history available |

**The training targets gave nearly identical forecast error.** B − A was **−0.000054**, with a paired 95% interval of **[−0.000166, +0.000046]**. The selectors kept exactly the same two frames on **91.4%** of matched episode–seed runs. B kept the cue pair 1.53 percentage points less often (95% interval −3.58 to +0.46 points).

**PaFu-KV had higher error on the same scenes.** PaFu-KV minus A was **+0.004278** [95% interval **+0.003815, +0.004760**]. The project’s original PaFu-KV run archived its scores, so we refit its write-once head on A and B’s 512 training pairs. A second refit on the original registered training set gave mean MSE **0.010584** and **24.9%** cue-pair retention on check2. PaFu-KV commits to a frame score when it enters memory. Both matched selectors can compare the three current candidates at eviction. The A/B comparison holds that decision rule fixed. [Scores and intervals](motion_summary.json) · [Per-seed choices and measured errors](motion/)

### What the Motion targets agree on

On the 1,024 fit episodes, the two tables agreed on the lower-loss candidate in **86.0%** of comparisons between two possible memories, averaging within each episode and omitting exact ties. Picking the single best pair in each table gave the same real-future minimum in **19.0%** of episodes. Picking the imitation minimum added **0.004020** real-future MSE on average over the per-episode hindsight minimum.

The squared-loss theorem compares expected risks when the full-history forecast equals the conditional mean. These fit-table comparisons use one realized future per episode. The two targets can therefore order most candidates alike and still disagree on the best pair in that episode. [Project theorem on output imitation and observed-future risk](../../docs/budgeted-memory-world-models-theory.tex)

## Hidden-CoG PushT

| Dataset | Forecast or selector | Feature MSE +6 | Feature MSE +12 | Mean MSE | Marker kept |
|---|---|---:|---:|---:|---:|
| v5c · distractors | A · observed-future training | 0.3060 | **0.4734** | 0.3897 | 99.7% |
| | B · full-history imitation | 0.3045 | **0.4618** | 0.3832 | 97.9% |
| | PaFu-KV · write-once | 0.3053 | **0.4587** | 0.3820 | 99.7% |
| | Full-history forecast | 0.3184 | **0.4876** | 0.4030 | All history available |
| v5b · marker alone | A · observed-future training | 0.3278 | **0.5011** | 0.4145 | 100.0% |
| | B · full-history imitation | 0.3294 | **0.4910** | 0.4102 | 99.7% |
| | PaFu-KV · write-once | 0.3312 | **0.5034** | 0.4173 | 100.0% |
| | Full-history forecast | 0.3341 | **0.5358** | 0.4349 | All history available |

**With distractors**, B − A at +12 was **−0.0116** (95% interval **[−0.0311, +0.0076]**). Averaging +6 and +12 gave **−0.0065** [−0.0205, +0.0065]. The selectors chose exactly the same frames in **2.4%** of runs, but both retained a marker in **281 of 288**. Those 281 runs account for −0.0093 of the overall −0.0116 difference. The binary marker metric leaves room for differences in which marker frame and companion frame reach the predictor. B minus PaFu-KV was +0.0031 at +12 [−0.0157, +0.0208].

**Without distractors**, B − A at +12 was **−0.0102** (95% interval **[−0.0218, +0.0010]**). Averaging the two horizons gave **−0.0043** [−0.0122, +0.0030]. The two selectors retained a marker in **287 of 288** runs and chose the same frame pair only **once**. In the secondary head-to-head comparison, B had lower +12 error than PaFu-KV by **0.0124** (B minus PaFu-KV interval **[−0.0244, −0.0007]**). These intervals are pointwise.

Both two-frame selectors had lower average +12 error than the full-history PushT forecast. The predictor was trained with zero, one or two older frames, so supplying all eligible frames also changes its input distribution. [Predictor training conditions](../../src/bounded_memory/environments/pusht/train_pusht_cog_predictor.py) · [Paired differences and per-seed MSE](pusht_summary.json) · [Full results panel](../pusht_baselines_20261204/panel.html#pusht)

## What was held fixed

| | Motion v2 | Hidden-CoG PushT |
|---|---|---|
| Fit and evaluation | Fit scene pairs 0–511. Score check2 pairs 1312–1823, with two siblings each. | Fit 2,880 episodes per variant. Score 96 validation episodes from 32 families per variant. v5c has distractor dots. v5b has the marker alone. |
| Readout and budget | Three frozen readers, the shared position decoder, two older frames and four recent frames. | The frozen predictor for each seed, two older frames and four recent frames. |
| Selector and training | Original width-256 stats selector and its exact expected loss over final pairs. Same normalization, initialization, optimizer, 50 epochs and last checkpoint. | Original deletion scorer, five behavior policies, 12 sampled decision times per episode plus the final decision when distinct, and two rounds of student rollouts. Each round fits the scorer for 30 epochs. |
| Loss | Coordinate MSE at +3 and +6, averaged across horizons and readers. Each reader supplies its own full-history target for B. | MSE over 5,120 standardized I-JEPA features at +6 and +12. Both horizons train the selector. +12 is the established primary evaluation horizon. |

The arms evaluate the same candidate pairs on Motion and all three possible deletions at each sampled state on PushT. B additionally needs one cached full-history forecast per training episode and reader. Both arms have the same predictor-call budget at deployment. Motion computes the exact expected training loss over reachable memories under the selector. PushT scores each surviving pair as if it were held until the query, turns the three costs into deletion probabilities, and fits the selector by cross-entropy. After the first fit, each PushT selector rolls out its own decisions, so the memories visited can differ even with the same sampling rule and seeds.

This is an **L2M-style output-imitation baseline** on the project’s selector. The published Learning-to-Memorize system also trains with internal features, denoising outputs and auxiliary penalties on a video generator. [Learning to Memorize, §3.3](https://arxiv.org/html/2611.01858v1#S3.SS3)

## Uncertainty

Each comparison pairs the methods on the same scenes and averages seeds 17, 29 and 43. The 95% intervals resample whole scene pairs on Motion (10,000 draws) or whole three-sibling families on PushT (50,000 draws). They quantify variation across scenes for those three fixed seeds. Positive B − A means that imitation increases forecast error.

The Torch replay reproduced every archived Arm A loss on Motion check2 to within 10⁻¹². On PushT, it reproduced all 576 archived Arm A frame pairs across the two datasets. The largest per-episode MSE change across the two horizons was below 5 × 10⁻⁷. [Motion training and scoring](../../scripts/train_scorer/motion_v2_matched_targets.py) · [Motion imitation targets](../../scripts/prepare_data/motion_v2_imitation.py) · [PushT training](../../src/bounded_memory/environments/pusht/retention_pusht_cog.py) · [Paired analysis](../../scripts/aggregate_results/matched_targets.py)
