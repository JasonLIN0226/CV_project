# Which trained selectors work on a pretrained PushT world model?

[Study design](protocol.md) · [Roadmap](../../docs/context-retention-for-pretrained-world-models.md#12-experimental-standards) · [Slurm launcher](../../torch/acquisition_learned.sbatch)

This panel uses the frozen A6 model trained on ordinary observations with dense history. It restricts the deployed memory to two older frames plus four recent frames. It asks about prediction on the original development families. The scores measure how well each selected history forecasts future image features under the logged actions. Establishing better physical choices requires the separate decision experiment.

## Complete H200 panel

[Verified findings](verified.md) · [Full table](results.md) · [Paired differences of differences](start_interaction.md)

On distractors, the primary cold-start comparison did not distinguish observed targets from full-prefix imitation. The final-supervised start followed by mixed DP had lower mixed forecast MSE than three of 14 trained control configurations by the interval rule. On clean PushT the same policy beat all 14. Clean final-query error still favored matched imitation, while the earlier-query advantage carried the mixed score. The clean result is secondary. The [sampled-credit study](../acquisition_sampled_20261213/protocol.md) is separate.

## PaFu-KV and supervised comparators

The [three-pair readout](results_pafu_3.md) compares both PaFu-KV adaptations and six supervised configurations with the archived B2b policies. After terminal supervision, mixed observed-future DP improves combined forecast error over both PaFu-KV adaptations on both renderings. The advantage shrinks with distractors. The write-once interval there barely excludes zero, and the third seed pair reverses both estimates. The [distractor breakdown](distractor_interim.md) gives the per-seed comparisons.

| Mixed MSE difference, DP minus control | Clean [95%] | Distractors [95%] |
|---|---:|---:|
| PaFu-KV write-once | −0.05269 [−0.06751, −0.03759] | −0.00904 [−0.01773, −0.00008] |
| PaFu-KV project rescoring | −0.04751 [−0.06246, −0.03260] | −0.01083 [−0.01944, −0.00201] |
| Same-start continued mixed CE | −0.01460 [−0.02294, −0.00643] | −0.00679 [−0.01440, +0.00099] |

The same-start CE comparison reveals a trade-off. On clean histories, DP improves earlier forecasts enough to offset a small increase in mean final error. With distractors its final forecasts improve and its earlier error increases slightly. The combined contrast with CE is inconclusive on distractors. These intervals are conditional on three fixed seed pairs across 32 reused families.

## Existing evidence

| Existing study | What can be compared directly |
|---|---|
| [Transfer](../acquisition_transfer_20261212/README.md) | A6 terminal DP refit versus deploying a policy trained on the A4 model. The latter tests transfer across world models. |
| [Output imitation](../acquisition_imitation_20261212_matched/results.md) | Cold terminal target swap. The paired intervals on both renderings include zero. The earlier fits used two hardware classes across seed pairs. |
| [Initialization](../acquisition_warm_20261212/protocol.md) | Supervised start and warm DP. The later B2b panel includes continued supervision at matched selector linear compute. |
| [B2b](../acquisition_crossover_20261212/results.md) | Frozen A6 on H200. Reuse all 11 cells, comprising cold terminal DP, two supervised starts and eight continuations. |
| [Delay curriculum](../acquisition_delay_20261213/protocol.md) | Native cold DP is comparable on the diagonal seeds. Modified display schedules change the training data. |
| [Earlier trained-policy comparison](../pusht_learned_comparison_20261212/protocol.md) | Uses a different world model and preprocessing. Its scores stay outside this panel. |

## Additional fits

The [imitation arm](../../scripts/train_scorer/acquisition_learned_targets.py) replaces the observed future with the frozen model’s full-prefix forecast **at each query**. Both targets use the same exact dynamic program for all later deletions. Warm continuations inherit information from their shared observed-future initialization. Cold starts isolate the target from that prior training. Every fit receives the original, unmodified trajectories.

The [PaFu-KV adaptations](../../scripts/train_scorer/acquisition_learned_pafu.py) reuse the [project’s auxiliary attention model and student training](../../src/bounded_memory/environments/pusht/other_baselines.py). Offline salience can use training observations through six frames beyond the final query. The write-once student sees a frame, its difference from the current frame, and a recent mean. The rescoring student also sees candidate-set context and age. It trains on pools visited by four fixed behavior policies. Sequence indices seed training sampling. Hidden simulator state, sibling comparisons and cue annotations are unavailable. Neither student uses the auxiliary model at deployment.

The main selector observes the stored and current projections, their difference, a recent mean, age and previous action features. It has 329,985 trainable parameters. Each policy uses two 128-dimensional float32 observation vectors, the historical action and time for each slot, and the same recent window. With int64 timestamps and float32 actions this is 1,056 bytes of historical content. PaFu-KV write-once adds 8 bytes for its stored scores. Parameter storage and temporary computation are separate. All use zero forecast calls for eviction and zero new simulator interactions.

## Execution record

| Torch job | Launcher arguments | Scope |
|---|---|---|
| 26494332 | `pack` | Two CPU tasks. All 2,880 training prefixes per rendering matched within 0.000004. |
| 26494558 | `pafu` | Six CPU tasks. The two students share the training-only attention model within each seed and rendering. |
| 26494572 | `targets` | Six H200 tasks. Six imitation continuations or cold fits and one cold mixed observed-outcome fit each. |
| 26494704 | `report --scope pafu --seeds 3` | Interim PaFu-KV and B2b results. |
| 26494705 | `report --scope all --seeds 1` | Interim first seed pair. |
| 26494706 | `report --scope all --seeds 3` | Complete panel. |
| 26495050 | `pafu`, task 0 | Failure-only retry of clean seed 17, conditional on failure of 26494558_0. |
| 26495051–26495053 | Same three reports | Conditional on the failure-only retry completing successfully and the corresponding target fits completing. |

All six PaFu-KV fits and 26494704 completed. Clean seed 17 took 20 minutes 58 seconds. The other five CPU tasks finished in under four minutes each. Slurm cancelled the failure-only retry and its dependent reports before they ran.

A submitted job establishes no outcome. The [reporter](../../scripts/aggregate_results/acquisition_learned.py) requires successful task receipts and verifies the associated checkpoints. The [synthetic tests](../../scripts/train_scorer/acquisition_learned_test.py) check prefix causality, decoded loss, streaming parity, tie handling and paired-family statistics. Reruns should use a distinct output folder to preserve the original fits.
