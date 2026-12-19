# Can a frozen world model use the content of two retained observations?

**Single prospective question, December 12, 2026.** On new marked PushT v5c trajectories, does the existing dense-history world model with its original two-slot selector improve final forecast error by a practically meaningful amount and use episode-specific visual content? Record the earlier cost even if all terminal requirements pass. These criteria were chosen after inspecting [development data](../acquisition_content_dev_20261212/development.md). Only the fresh sample can test them prospectively.

This is an in-distribution forecast study under [§12](../../docs/context-retention-for-pretrained-world-models.md#12-experimental-standards). It cannot establish physical task success, generalization to unmarked dynamics, superiority over other learned policies, or that two slots suffice during world-model training. The original evaluation split remains closed for a separate joint study.

## Authorization and sample

The [development design](../acquisition_content_dev_20261212/design.json) stays disabled and unchanged. A separate [candidate manifest](candidate.json) pins this plan, the exact development replay, source digests, runtime versions, encoder, bases, model weights and selector checkpoints. Before collecting a fresh trajectory, obtain project-internal review of the exact candidate SHA-256 by the coordinating agent. This is an internal protocol check, with no claim of personal sign-off by the researcher or external preregistration. Only an approval file naming this digest and the decision `approve_single_fresh_v5c_run` authorizes one run. A candidate on its own grants no access. Keep validation and replication receipts in separate directories. Never update any fitted parameters or previous results.

1. Use the original [v5c generator](../../src/bounded_memory/environments/pusht/prepare_pusht_cog_marker_v5c_data.py) with a four-pixel marker radius and two distractors. Try seeds 2026960000 through 2026960998 inclusive in increasing order, stopping at the first 32 valid physical families. This block is disjoint from train, validation and evaluation blocks beginning at 2026161000, 2026162000 and 2026163000. Never invoke the all-splits collector.
2. Apply the original class-symmetric validity checks only. Reject pre-test contact, differences outside the marker frames before test contact, bounds violations or premature test contact. Record rejected seeds and reasons. Keep three siblings with the generator's original seeded class shuffle and identical planned controls. Keep all 96 trajectories regardless of forecast accuracy, cue recoverability, outcome separation or intervention response. Do not filter on the generator's informativeness flag.
3. Stop if the block yields too few valid families, verification fails or any trajectory is incomplete. No redraw, exclusions, optional stopping, revised thresholds or alternate checkpoint. Preserve failures and inconclusive results. An infrastructure interruption requires review of provenance and any partial outputs before resuming the same sample.

## Frozen system and deployment

Use the pinned `facebook/ijepa_vith14_1k` revision `f157467ea509bc356ff9f61fd3c0d840eec5e04e`, grid2 pooling in float32 on one H200. Encode each 96 × 96 RGB trajectory separately with batches of up to 64 frames. Reuse the unchanged ordinary-training standardization, rank-128 input projection, rank-128 output basis and horizon offsets. Neither annotated cue times, hidden parameters, sibling identities nor future observations enter the selector or predictor. Family groupings are for checks, interventions and paired inference only.

Freeze the [A0 and A6 models](../acquisition_pusht_20261212/results.md), A-empty and the [original observed-future A6 transfer selector](../acquisition_transfer_20261212/results.md). The world models used 60 epochs on 2,880 training trajectories. A6 fits a residual correction against the frozen recent-only backbone using the full archive. The primary selector used a random start, exact expected terminal risk against recorded futures, 30 epochs and 1,350 updates. Keep the final checkpoints for the fixed world-model and selector seed pairs (17, 113), (29, 127), (43, 149). The later warm-start and crossover fits are ineligible.

The final query q is the last gap frame before the test push, in frames 50–56. Repeat the complete causal deployment at q − 20. The predictor receives four recent observations with preceding actions and the next 12 planned controls. Each historical slot carries 128 float32 features, two float32 preceding action coordinates (zero at frame zero) and an int64 timestamp, 528 bytes per slot or 1,056 bytes beyond the shared recent stream. Age derives from that timestamp. Start with frames 0 and 1. At each overflow from frame 6 through the query, drop the highest-scoring item from the two stored frames and the newly expired frame, breaking ties by first index. Only the current and recent stream, preceding actions, age and those three items may influence selection. No replay, recurrent state, cue labels or access to the future commands in selection. Use greedy inference on CPU with four threads at both clocks.

## Arms and intervention

| Arm | Inputs and operation |
|---|---|
| L | A6 with the two greedily retained slots from the primary selector |
| A0 | Frozen recent-only world model |
| A-empty | Same backbone with the separately trained empty-memory adapter |
| Masked | A6 with both stored slots and all their metadata masked |
| Alternative sibling | Same A6 at L's exact two selected timestamps with both images replaced by the corresponding features of one other sibling |
| Learned diagnostics | Trained full-forecast imitation on matching hardware and the original A4 selector deployed on A6 |
| Fixed diagnostics | FIFO, exact uniform reservoir expectation over feasible pairs and maximum visual distance, all on A6 |
| Full | A6 with all historical slots, an unbounded reference |

For each original trajectory and clock, make one separate forecast for each of the two other siblings' replacements. Average the **two errors**. Do not average predictions or rerun selection. Preserve original targets, query, recent inputs, timestamps, ages and actions. Check exact equality of sibling actions and clocks and a maximum absolute recent-context discrepancy of 0.0001. Include unchanged swaps. This intervention tests content use conditional on the original selection times.

## Error and decision rules

At each clock t, score the full 5,120-dimensional standardized feature change from t to t + h using the observed future and the original training standard deviation. Compute mean squared error over coordinates, average h = 6 and 12 equally, then average the three siblings and all three fixed seed pairs within each family. Average the 32 resulting paired family values. Preserve episode-by-horizon losses, retained indices, per-seed means and per-family scores. Resample the 32 physical families with replacement 20,000 times using NumPy's default generator seeded 6121729. Use identical draws for all arms and clocks, keeping siblings and fitted seeds together. Report two-sided percentile intervals at 0.025 and 0.975, conditional on these fits.

| Required contrast | Passing rule for the upper 95% interval endpoint |
|---|---|
| Final L − 0.95 × A0 | Strictly below zero |
| Final L − 0.95 × A-empty | Strictly below zero |
| Final L − masked | Strictly below zero |
| Final L − alternative sibling | Strictly below zero |
| Earlier L − 1.05 × earlier A0 | At most zero, assessed separately |

Require **all four final gates** for the single terminal-content claim. A positive lower endpoint contradicts the corresponding directional requirement. An interval straddling zero is inconclusive and fails that gate. The 5% thresholds are practical forecast criteria with no implied control benefit. Report earlier preservation and its paired interval independently in every outcome. A failed earlier gate prevents a claim of preserved earlier accuracy, even after a terminal success. All other intervals are descriptive, including learned comparisons.

## Execution record

Use the [Slurm launcher](../../torch/acquisition_content_replication.sbatch) for [collection](../../scripts/prepare_data/acquisition_content_replication.py), [extraction](../../scripts/encode/acquisition_content_replication.py) and [CPU projection and scoring](../../scripts/evaluate/acquisition_content_replication.py) in that order. Run `encode` with one H200 and four threads. Hash all stored unprojected features. Run `score` with `A6_CPU_REPLAY=1` and eight allocated cores on a single CPU host. Require eight threads during projection and four during scoring. The exact CPU model, runtime versions and instruction set from this development pass must also match during replication. The candidate is generated by `manifest validation` with `A6_CPU_REPLAY=1`.

After all encoder features matched, the initial GPU-host rehearsal using four threads failed exact input projection by up to 0.0000028611. A [separate CPU check](validation/projection_probe_26457626.json) reproduced that difference at four threads and reproduced all nine archived tensors exactly at the original eight. Use that exact eight-then-four order for both validation and any approved replication. Additional queued checks pinned to the original hosts cs707 and cs608 remain development diagnostics in separate files. They cannot create or change a candidate. No numerical tolerance is added.

Require successful predecessors and intact artifact hashes. Before accepting a candidate, replay all 96 known validation episodes through the same pipeline. Require exact agreement for RGB, controls, timestamps, encoded features, projected tensors, greedy paths, individual scores and paired statistics. A mismatch halts progress. The [integrity checks](../../scripts/evaluate/acquisition_content_control.py) enforce runtime and manifest identity at each replication stage.

The fresh run permits zero optimizer updates, zero teacher fitting and no policy-controlled simulator reruns. Log accepted and rejected seeds, RGB frames, actions and Slurm elapsed times by stage. At each query and fit the score record counts 96 shared recent forecasts, 96 additional recent calls for the reservoir table, 10 adapter forecasts per episode and one more per legal reservoir pair. Each learned selector makes one streaming pass per episode at each clock. Report the separate historical [training costs](../acquisition_transfer_20261212/results.md#incremental-fitting-and-deployment-costs) and [matched imitation control](../acquisition_imitation_20261212_matched/results.md). Preserve the candidate, approval, receipts, per-episode outcomes and both decision readouts together.
