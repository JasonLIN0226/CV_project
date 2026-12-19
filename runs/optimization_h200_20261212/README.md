# PushT optimization · H200 replication

**Question.** Do initialization, temperature and shorter retention delays change what the selector learns? Keep the history-capable world model, time ordering, terminal and mixed objectives, 2,880 training examples, 96 development examples and the two-slot budget fixed. This is the historical world model trained with privileged preprocessing. The [neutral test](../acquisition_crossover_20261212/protocol.md) is separate.

## Why another run?

The original L40S grid was incomplete. The [paired repetition](../optimization_crossover_20261212/repeatability.md) also showed that one clean mixed-feedback contrast changed sign across runs. The hardware and execution both changed. All grid estimates in this directory require one GPU type and common PyTorch and CUDA versions. Do not fill missing H200 cells from another device.

## Evidence and controls

- [B2a continued supervision](../optimization_continue_20261212/protocol.md) and [B2b crossed starts](../optimization_crossover_20261212/README.md) compare changing the learning rule with spending the same additional selector linear multiply-accumulates on cross-entropy. They do not equalize optimizer steps or runtime.
- [B2 through B5 protocol](../optimization_pusht_20261212/protocol.md) defines random initialization with fixed temperature (B1) or annealing (B2) and supervised initialization with fixed temperature (B3) or annealing (B4). The B0 reference uses its archived supervised weights. The extended B1 control accounts for the supervised pretraining compute.
- [B6 protocol](../optimization_pusht_20261212/curriculum.md) compares an increasing-delay curriculum to a shuffled schedule with the same durations and to the native schedule. Attention to the annotated display is a diagnostic. No annotation enters the selector.
- [Learned competitors](learned/full/README.md) use the three matching seed pairs. On clean data, fixed-temperature B3 has higher terminal MSE than matched full-history imitation by 0.00938 [0.00061, 0.01874]. The distractor difference is 0.00455 [−0.00602, 0.01555]. PaFu-KV differences are inconclusive. The world model, development episodes, recent window and two historical slots agree across these systems. Training cost and retained representation can differ.
- The [SPACE adaptation](../space_pusht_20261212/README.md) is a separate comparison to a retrieval bank. It gets a twelve-step action plan at writes. Resource use and information differ from the neural policies.

## Interim results with world-model seed 17

[Temperature and initialization](first.md) · [Equal total selector compute](compute_first.md) · [SPACE](space/first.md) · [Continued supervision](../roadmap_20261212/local_reports/h200/reports/first_both/README.md) · [Credit and survival](../roadmap_20261212/local_reports/h200/reports/nodes_first/README.md)

**Does changing the learning rule help?** With the final query as the sole training objective, neither rendering showed a clear improvement over continued supervision. With mixed training and distractors, fixed-temperature DP lowered final MSE by 0.03991 [0.02189, 0.05904] relative to continued supervision and by 0.03097 [0.01639, 0.04597] relative to the unchanged supervised start. Against continued supervision, the cue retention rate increased by 14.24 percentage points [9.03, 20.14] and earlier MSE increased by 0.02367 [0.00971, 0.03806]. The change in the actual mixed objective was −0.00812 [−0.01636, +0.00003]. This is evidence for a shift toward late accuracy. The interval for the combined loss includes zero.

The Mac calculated these paired estimates from Torch outputs for world-model seed 17 and three selector seeds. This comparison uses a different supervised start for each feedback schedule. The [crossed-start study](../optimization_crossover_20261212/README.md) holds the start fixed across objectives.

Torch job 26435792 paired selector seeds 17, 29 and 43 and resampled 32 development families. With distractors and mixed feedback, supervised initialization lowered final MSE relative to spending the same total linear compute on random-start DP by 0.17250 [0.12711, 0.21762]. Earlier MSE increased by 0.06525 [0.03674, 0.09282]. Combined MSE decreased by 0.05363 [0.03286, 0.07458]. The matched control credits the cost of pretraining to the random-start arm as extra optimization steps. This tests initialization against random training. The separate B2a comparison tests switching rules after the same initialization.

With a random start, annealing lowered final MSE on terminal distractor training by 0.1255 [0.0949, 0.1562]. The corresponding contrast for mixed training was essentially zero. With supervised initialization, every final-MSE interval for annealing included zero. These results cannot be generalized across world models from seed 17 alone.

In the same interim panel warm DP lowered final MSE relative to adapted SPACE by 0.18537 [0.13974, 0.22864] on clean trajectories and 0.16684 [0.12376, 0.20874] with distractors. The unchanged supervised start already achieved 0.42064 and 0.38629 compared with 0.42318 and 0.38329 after DP. The SPACE comparison alone cannot attribute the gap to RL.

## Execution receipts

The [materializer](../../scripts/prepare_data/roadmap_b.py) copied the supervised checkpoints, matching B3 checkpoints for epochs 0–30 and their receipts into isolated storage. It checked the frozen world-model identity, training and validation counts, B3 epoch-zero tensors and final hashes. Existing delay tables remain read-only inputs. B3 uses 35 verified H200 fits from B2b. For the remaining terminal v5c pair (world model 29, selector 17), B2b had rebuilt the supervised start. Here the original archived tensors are used for DP. The original supervised data replay did not match, so the paired continued-supervision comparison excludes that cell. [Rebuilt-start sensitivity](../optimization_crossover_20261212/cross_both.md)

| Torch job | Purpose |
|---|---|
| 26431058 | CUDA graph and gradient checks |
| 26431183 | Input audit, 18 tasks |
| 26431241 | H200 fits and extended random-start control |
| 26431242 | H200 matched delay schedules |
| 26431243, 26431244 | CPU analysis of credit, survival and saturation |
| 26431245 | Full paired aggregation reassigned to the Mac while pending |
| 26431549 | Three matching seed pairs against learned competitors |
| 26431550 | Paired SPACE comparison reassigned to the Mac while pending |
| 26431551, 26431552 | Torch CPU rescore of CE, fixed DP and annealed DP. B2a aggregation reassigned to the Mac while pending |

[Local execution record](../roadmap_20261212/local_reports/README.md) · [Report readiness and validation](../roadmap_20261212/local_reports/h200/README.md)

The [launcher](../../torch/roadmap_b.sbatch) indexes world-model seed by integer division of the index by six, rendering by the middle binary digit, and selector seed by remainder modulo three. Seeds are 17, 29 and 43. Preparation precedes fitting. Each delay and analysis task waits for the matching fit. Reports require complete input grids. Jobs listed above are submission receipts. Count a scientific result only when a validated report is linked.
