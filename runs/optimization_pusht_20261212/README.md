# When a useful observation receives little credit

**Development finding.** With the historical mixed-loss PushT policy and two memory slots, keeping the final marked observation has a small adverse expected effect under the policy's own continuation. Forbidding later deletion increases its value at the full horizon. The sign reversal is clear on both training panels and only on the distractor rendering of the development panel. This identifies how the continuation changes the cost of a decision. It leaves open why training reached this policy and whether a practical intervention can improve deployment.

[Intervention results](survival.md) · [Family outcomes](survival.json) · [Experimental design](protocol.md) · [Delay protocol](curriculum.md) · [Configuration and Slurm ledger](jobs.json)

## Completed intervention

Each row averages three existing matched reader and actor pairs on a fixed diagnostic panel of 24 training families. Natural incoming memory follows the actual stochastic prefix. The keep branch gives equal weight to the two ways to retain the newly arrived observation. The change in mixed loss from keeping rather than dropping it is reported as a benefit, so larger is better. The 95% intervals use paired family resampling conditional on seeds.

| Training variant | Original continuation | Full protection of that observation |
|---|---:|---:|
| Clean | −0.0036 [−0.0041, −0.0032] | +0.0781 [+0.0640, +0.0949] |
| Distractors | −0.0017 [−0.0020, −0.0014] | +0.1136 [+0.0965, +0.1326] |

On clean trajectories, protecting the cue can increase both the early cost and the final benefit. At 75% protection the early penalty rises and the final benefit remains negligible. At full protection the final benefit of 0.3955 exceeds the early cost of 0.2393. This is a comparison of specified continuations. Full protection uses privileged knowledge and cannot be a deployed baseline. The paired intervention analysis also varies the budget and the number of later decisions.

### Development replication

The [prespecified check](survival_development_plan.md) repeated the intervention on all 32 reused development families, keeping the original fits. The natural incoming distribution, two slots and full horizon give the following [paired results](survival_development.md).

| Rendering | Own continuation | Full protection | Paired change |
|---|---:|---:|---:|
| Clean | −0.0025 [−0.0030, −0.0021] | +0.0242 [−0.0006, +0.0482] | +0.0267 [+0.0021, +0.0507] |
| Distractors | −0.0012 [−0.0016, −0.0009] | +0.0500 [+0.0279, +0.0705] | +0.0513 [+0.0292, +0.0717] |

**The joint criterion failed.** Both changes are positive, but the interval under protection includes zero on clean trajectories. At 5, 10 and 20 remaining decisions the paired change is negative in both renderings. These earlier queries also change the prediction target, so they cannot isolate an effect of delay alone. The panels are exploratory and use a historically cue-supervised reader.

## Matched objectives on the original frozen readers

The [three-seed B5 report](objectives_all.md) includes 144 fits across two renderings, two feedback schedules, three reader–actor pairs, four continuation rules and three losses. The current continuation here is the **frozen starting selector**. All three losses train on the same incoming memories and branch costs for that continuation. The policy is deployed greedily. This one-round comparison cannot measure the benefit of updating later choices throughout training.

With mixed feedback, minimizing expected branch cost kept a marked frame more often than fitting soft hindsight labels. The table gives direct risk minus soft labels for the frozen starting selector's continuation. Intervals are paired over 32 development families, conditional on three seeds. Negative error differences favor direct risk.

| Difference, 95% interval | Clean | Distractors |
|---|---:|---:|
| Terminal MSE | −0.10771 [−0.13225, −0.08327] | −0.03422 [−0.05255, −0.01707] |
| Earlier MSE | +0.13662 [+0.11939, +0.15406] | +0.03125 [+0.01544, +0.04791] |
| Equal-weight MSE | +0.01446 [+0.00197, +0.02761] | −0.00149 [−0.00969, +0.00594] |
| Terminal cue retention, percentage points | +39.93 [+35.42, +43.75] | +17.36 [+10.07, +24.65] |

The terminal advantage comes with a cost at earlier queries. With terminal supervision alone, the same terminal contrasts were +0.00070 [−0.00267, +0.00465] and −0.00295 [−0.00940, +0.00319], respectively. Under mixed feedback, action-cost regression versus soft labels has inconclusive terminal differences on both renderings, −0.00982 [−0.02944, +0.00425] and −0.01270 [−0.02701, +0.00013].

Changing only the continuation also has no uniform winner. Under mixed training and direct risk, the frozen selector versus reservoir improves terminal MSE on clean inputs by 0.05097 and worsens it with distractors by 0.08398.

## Other comparisons

The full simulator replay passed on both renderings. Each used the same 960 training and 32 development families, three siblings apiece. All 2,976 original observation sequences and action streams per rendering matched exactly. The four shorter schedules produced 11,520 matched training suffixes per rendering. Native training delays span 34–48 decisions. The earlier display spans 44–50 on development families.

The [clean encoding](v5b/delay_encoding.json) and [distractor encoding](v5c/delay_encoding.json) completed on H200. Both matched their archived reference exactly across all 256 compatibility frames. Each encoded 43,200 changed training frames and 576 changed development frames. The clean retry followed a failed L40S compatibility check with the original tolerances unchanged. This verifies the representations, leaving cost tables and selector outcomes to be checked separately.

Job submission is separate from completion. The ledger lists specific jobs, including the initial replay import failure. Slurm dependencies prevent a report from aggregating failed prerequisite jobs. Treat any missing report as unfinished. Raw model weights and complete epoch snapshots remain in the Torch scratch study directory. The synchronized folder holds separate reports for each fitted reader and policy, along with the intervention panels.

| Study | Comparison | Receipt when complete |
|---|---|---|
| B2 | B0–B4 under terminal and mixed feedback, first reader then crossed readers and actors | first.md, cross.md |
| B2 compute | Extra B1 updates to match B3 including the warm start | compute_first.md, compute_all.md |
| B3 | Reach, probabilities, current-policy costs and shared parameter gradients | nodes_first.md, nodes_all.md |
| B4 | Independent interventions on later deletion, with earlier and later forecasts separated | [Training](survival.md) · [Development](survival_development.md) |
| B5 | Three objectives for each of four continuations on fixed decision records | [First seed](objectives_first.md), [all three](objectives_all.md) |
| B6 | Native, increasing, shuffled. Original query and earlier-display stress test | delay_first.md, delay_all.md |
| B6 diagnostics | Each curriculum scored on the same native training panel | delay-nodes_first.md, delay-nodes_all.md |

**Aggregation.** Each table has a matching JSON file. First-reader B2, B3 and B6 reports condition on reader 17 and three selector seeds. The corresponding full reports cross every reader and actor seed. B5 first uses one diagonal pair, then all three diagonal pairs. All comparisons use the frozen development protocol. The historical B reader was trained using cue-labelled memories and paired preprocessing. Its absolute error cannot be compared directly with the annotation-free A reader's error as a clean test of the selector.

## Technical checks

- The dynamic program was checked against exhaustive short paths for stochastic costs, all actions, common temperatures, gradients and the greedy path. The additional GPU test compares graph replay with ordinary differentiation after changing parameters, batches and temperatures. Main GPU fits require that check on their accelerator.
- [Node analysis](../../scripts/evaluate/optimization_pusht_nodes.py) accumulates the true reach-weighted contributions to the parameter gradient before clipping. It reports the norm of the sum and the sum of per-clock norms. At the final cue arrival, it stores all three action probabilities and centered costs. For naturally visited nodes it multiplies before averaging. For the fixed incoming pair the signed product uses unit conditional reach. Its actual reach is stored separately. The natural conditional survival ratio weights acceptance under the policy. The forced two-way survival score is a separate diagnostic.
- [Short-episode verification](../../tests/pusht/test_optimization_pusht_credit.py) passed all four tests on Torch, including agreement of local node gradients aggregated through the shared scorer with exhaustive differentiation. [Delay checks](../../tests/pusht/test_optimization_pusht_delay.py) passed for overlap, schedule identity and direct multi-horizon decoding.
- Delay replays require original observations, actions, query context and future frames to match exactly. Edited image encodings must pass the compatibility check before costs are rebuilt. Compare the final costs for untouched recent pairs to the original reader as a separate invariance test.
- Compute controls match linear multiply–accumulates within half a padded update. They do not equalize wall time. Each arm receives the same number of candidate-memory decisions in the delay comparison. Incremental simulations and encoding are reported alongside reusable costs.

## Reproduction map

Use the [main launcher](../../torch/optimization_pusht.sbatch) inside Torch Slurm and [delay launcher](../../torch/optimization_pusht_delay.sbatch) for replay and encoding. The array index, seeds and job identifiers are in [jobs.json](jobs.json). The primary run uses one accelerator type throughout B2 and B6 selector fitting. No test-set evaluation is part of these jobs.

| Stage | Input | Program |
|---|---|---|
| Warm and fit | Existing frozen reader and cached tables | [Fixed survivors](../../scripts/train_scorer/optimization_pusht_warm.py) · [Exact training](../../scripts/train_scorer/optimization_pusht.py) |
| Diagnostics and compute | Epoch snapshots and exact branch costs | [Nodes](../../scripts/evaluate/optimization_pusht_nodes.py) · [Compute](../../scripts/train_scorer/optimization_pusht_compute.py) |
| Continuation and loss | Warm snapshot | [Fixed records](../../scripts/train_scorer/optimization_pusht_objectives.py) |
| Curriculum | Archived development and training episodes | [Replay](../../scripts/prepare_data/optimization_pusht_delay.py) · [Encode](../../scripts/encode/optimization_pusht_delay.py) · [New costs](../../scripts/prepare_data/optimization_pusht_tables.py) · [Train](../../scripts/train_scorer/optimization_pusht_delay.py) |
| Paired estimates | Checked per-seed outputs | [Main](../../scripts/aggregate_results/optimization_pusht.py) · [Further contrasts](../../scripts/aggregate_results/optimization_pusht_detail.py) |
