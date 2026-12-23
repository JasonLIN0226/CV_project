# Can a sampled critic learn which observations work together?

**Four-task result.** The sampled backward actor-critic reached **72.68%** success on modified FetchSlide, 11.18 percentage points above neural imitation. The exhaustive fitted policy is 1.05 points ahead, with a paired interval spanning zero. The task-specific peak rule still wins. The [same configuration on video](transfer/results.md) had higher error than the strongest learned selector in every condition. These comparisons reuse previously inspected evaluation splits.

**Scope.** The [previous LIBERO screening](libero.md) is outside the paper comparison. No additional LIBERO jobs were run.

## Same policy settings across the four tasks

The primary actor-critic uses the [FetchSlide settings](kernel/selection.json). Each column uses one configuration, with weights fitted separately by task and seed. Centered changes landmark sampling and fits cost differences within episodes. PG start uses a frozen neural policy-gradient actor in addition to three critic passes. All columns use the same frozen world model for each matched evaluation. PG is the tuned neural policy gradient. The last column gives the best observed learned eviction control for each row, including the exhaustive table on FetchSlide.

| Task | [PG](../unified_tuning_20261220/results.md) | [Actor-critic](transfer/results.md) | [Centered](refinement/results.md) | [PG start](prior/results.md) | Best learned control |
|---|---:|---:|---:|---:|---|
| Turn, 25 frames, accuracy ↑ | 87.37% | 59.64% | 71.22% | 87.37% | 88.80% local labels |
| Turn, 41 frames, accuracy ↑ | 86.98% | 51.43% | 62.63% | 86.98% | 94.53% local labels |
| Occlusion, MSE ↓ | 0.006395 | 0.014986 | 0.010897 | 0.006397 | 0.006387 reservoir continuation |
| Clean PushT, MSE ↓ | 0.397646 | 0.406076 | 0.406937 | 0.397417 | 0.391243 cached sampled gradient |
| PushT with distractors, MSE ↓ | 0.519109 | 0.521762 | 0.520613 | 0.519155 | 0.518316 exact gradient |
| [Modified FetchSlide](kernel/results.md), success ↑ | 45.26% | 72.68% | 70.87% | 65.56% | 73.73% fitted future regret |

The turn and occlusion tasks score the final query. PushT weights the average of earlier errors and the final error equally. The linked reports include cued-turn MSE, full-history results, other controls and pointwise 95% intervals. Paired comparisons resample whole scenes, families or setups after averaging siblings and three fixed fits. They condition on these fits and omit model selection uncertainty. The strongest controls on PushT both start from supervised training on early and final queries with cached costs. Training resources differ.

**Centering.** The [training-group selection](refinement/selection.json) chose centered regression over incoming or pooled landmarks alone. Relative to the primary fit, long-turn accuracy improved by 11.20 points [7.81, 14.45]. Occlusion MSE fell by 0.004089 [0.003435, 0.004738]. Distractor MSE also fell. The change on clean PushT was inconclusive and robot success dropped by 1.81 points [0.87, 2.73].

**Initialization.** The neural start recovered most of the video performance. For occlusion, the MSE difference from the best learned control was +0.000010 [−0.000028, +0.000059]. Clean PushT MSE changed by −0.000229 [−0.000743, +0.000141] versus the starting neural policy. Robot success gained 20.30 points [18.40, 22.12] over that starting policy but lost 7.12 [5.57, 8.65] versus the primary actor-critic. This variant adds both compute and policy storage.

## What happens to the evidence?

After the last arrow frame became eligible on [long cued turns](paths/gate-both.md), 83.33% of videos still had an arrow in memory. Only 3.65% did at the query. On [occlusion](paths/motion-stats.md), the failure came earlier. Only 17.87% kept both position frames when the second became eligible. This fell to 17.06% at the query. The [clean PushT marker](transfer/marker_retention.md) survived to the last query in 9.38% of videos, compared with 82.64% under the tuned policy gradient. Cue labels were applied after checking the saved indices. Retention alone does not prove the model used a cue.

[Clean PushT](paths/pusht-clean.md) and [distractor PushT](paths/pusht-distractors.md) expose a difference between initial selection and survival. The direct actor retained a marker as soon as the last marker frame became eligible in 50.69% and 76.04% of videos respectively. The final rates were 9.38% and 2.78%. The [neural start](prior/marker_retention.md) recovered 82.64% retention on clean videos and reached only 1.39% with distractors.

## What changed on FetchSlide?

The robot observes a stream of 16 probe responses. It can keep two one-byte records. The same frozen world model and planner use the final memory to choose one of 64 physical loads. A near and a far puck must move the requested distances after the stroke. The [original physical study](../fetch_critic_20261219/README.md) describes how the simulator outcomes were collected.

The critic estimates the cost of the two records **together**, including later evictions. It fits the last decision from sampled failures and works backward through the sampled paths. At each preceding step it uses the next critic to estimate future cost under the locally improved policy. Kernel features let similar observations share evidence. Only the actor and its feature map are needed at deployment. See the [equations](method.md), [backward fitting code](../../scripts/train_scorer/backward_actor.py) and [feature map](../../scripts/train_scorer/kernel_actor.py).

| Method | Success (%) | Source |
|---|---:|---|
| Tuned sampled policy gradient | 45.26 | [Original study](../unified_tuning_20261220/fetch_diagnostic.md) |
| Neural one-step actor-critic | 36.93 | [Report](results.md) |
| Sampled fitted Q iteration | 36.34 | [Report](results.md) |
| Policy gradient with a corrected critic baseline | 57.32 | [Report](results.md) |
| Neural full-history imitation, supervised start | 61.50 | [Matched replay](kernel/results.md) |
| Sampled backward actor-critic with random features | 68.28 | [Report](backward/results.md) |
| **Sampled backward actor-critic with kernel features** | **72.68** | [Report](kernel/results.md) |
| Exhaustive fitted future regret | 73.73 | [Matched replay](kernel/results.md) |
| Independent-arrival planner | 75.32 | [Matched replay](kernel/results.md) |
| Task-specific peak rule | 76.12 | [Matched replay](kernel/results.md) |
| Full history, exceeds the budget | 92.79 | [Matched replay](kernel/results.md) |

The kernel actor gained 27.42 points [24.96, 29.81] over tuned policy gradient and 11.18 [9.36, 12.91] over neural imitation. The differences against exhaustive fitted regret and the peak rule were −1.05 [−2.25, 0.15] and −3.44 [−5.44, −1.44]. The first interval allows a loss greater than two points. It cannot establish equivalence.

The tuned selector preserved both roles more often than the kernel actor (97.53% versus 93.31%). Yet the retained pair itself would have succeeded on only 43.60% of inventories, versus 71.53% with the kernel actor. This points to compatibility as an important difference. The actual planner can load a different pair. Optimization, coverage, representation and training cost changed together. [Single-deletion diagnostics](audit.md) cover the three initial neural controls.

## Scope and resource use

Each kernel fit used 16 paths per inventory, three passes and 1,548,288 deletion decisions. After deduplicating within a pass, 80,672–81,845 memory-dependent forecasts were required per fit, about 29% of the 276,480 exhaustive pair forecasts. This excludes model selection. The frozen world model still uses an empirical response map, and the simulator archive contains the outcomes of alternative physical loads. No table over feasible memories was built for the sampled actor. At fixed feature dimension, budget, passes and paths, the number of sampled transitions is linear in episode length. Training stores the trajectories and solves a dense feature regression at each clock.

Fewer forecasts do not establish a wall-time advantage. Kernel fits took 39–40 seconds each on two allocated CPU cores. The [earlier timing audit](../fetch_critic_20261219/timing.md) measured about 1.12 seconds for exhaustive preparation and 0.071 seconds for the table fit on this small task. Hardware and implementations differ. These runs collected no new physical outcomes.

Configuration choices used 12 held-out training setups and two development seeds. Refits used 48 training setups and three seeds. The evaluation reuses 64 previously inspected setups with 128 inventories each. We averaged over inventories and fixed seeds within setup, then resampled setups jointly 20,000 times. Intervals are pointwise and omit selection uncertainty. The [checkpoint replay](replay.md) verified every retained pair and command for the six backward fits. It also gives the kernel gain over random features, 4.40 points [3.37, 5.41].

## Torch job record

All compute used scheduled CPU jobs through [sampled_value.sbatch](../../torch/sampled_value.sbatch). The frozen files and their expected hashes are specified in the [FetchSlide adapter](../../scripts/train_scorer/unified_fetch.py). Use an isolated output tree for reruns. The fit code protects completed scores.

| Stage | Slurm IDs in execution order |
|---|---|
| [Numerical checks](../../scripts/train_scorer/check_sampled_value.py), [neural controls](protocol.md), report, audit | 27432320, 27432349, 27432379, 27432380, 27432575 |
| [Backward regression](backward/protocol.md), selection, refits, report | 27432694, 27432697, 27432698, 27432699 |
| [Kernel features](kernel/protocol.md), selection, refits, report | 27432987, 27432988, 27432989, 27432990 |
| [Deployment replay](../../scripts/aggregate_results/verify_backward.py) | 27433096 |
| [Primary transfer](transfer/protocol.md) on clean PushT, PushT with distractors, occlusion and cued turn, control check, paired report, marker check | 27437934–27437937, 27438167, 27438265, 27438679 |
| [Landmark and centering study](refinement/protocol.md), [selection](refinement/selection.json), refits, paired report, markers, physical replay | 27438253, 27438254, 27438261–27438263, 27438267, 27438877–27438880, 27438882, 27438901, 27438907, 27439360 |
| [Neural initialization](prior/protocol.md), physical replay, checkpoint check, paired report, markers | 27438781–27438785, 27438884, 27439099, 27438909, 27438910 |
| [Greedy path replay](../../scripts/aggregate_results/kernel_path_audit.py) on cued turn, occlusion, clean PushT and PushT with distractors | 27439356–27439359 |
| Final paired reports for direct, initialized and centered actors, treating roundoff below 32 double-precision epsilons in rate contrasts as zero | 27440561–27440563 |
| [LIBERO archive verification](../../scripts/train_scorer/unified_libero.py), [calibration](precision-protocol.md), prefix-only replay, [privileged bounds](precision-ceilings.md) | 27432351, 27432766, 27433141, 27433210 |

For the neural controls, use the launcher modes `check`, `dev` (array 0–5), `fit` (0–8) and `report`. For each of `scripts.train_scorer.backward_actor` and `scripts.train_scorer.kernel_actor`, use launcher mode `run` followed by the module and stage `dev` (0–7), `select` (single job) and `fit` (0–2), with successful completion required between stages. Use `run scripts.aggregate_results.sampled_value_fetch runs/sampled_value_20261221/kernel kernel` for the kernel report and replace both occurrences of `kernel` with `backward` for the other fit. Finish with `run scripts.aggregate_results.verify_backward`.

### Reproducing the four-task comparison

Use a separate run directory with the same frozen assets, [original task configurations](../unified_retention_20261220/protocol.md), [tuned neural checkpoints](../unified_tuning_20261220/README.md), FetchSlide selection and evaluation records. Keep all source and protocol files used for fitting unchanged. Each line below gives arguments to `torch/sampled_value.sbatch run`. Submit with Slurm, two CPU cores and 7 GiB of RAM. Use one array per cell. Use `gate/validation`, `motion/stats`, `pusht/clean`, `pusht/distractors` and, where indicated, `fetch/pickup`. Cued turn automatically replays both history lengths from the same weights.

| Module and arguments | Array | Inputs |
|---|---|---|
| `scripts.train_scorer.kernel_transfer CELL` | 0–2 | Four video conditions. Reuse the original three kernel fits for the robot. |
| `scripts.train_scorer.kernel_refinement dev CELL` | 0–5 | All five conditions |
| `scripts.train_scorer.kernel_refinement select` | Single | All 30 development fits |
| `scripts.train_scorer.kernel_refinement fit CELL` | 0–2 | Same saved selection for all five conditions |
| `scripts.train_scorer.kernel_prior CELL` | 0–2 | All five conditions and the tuned neural checkpoints |
| `scripts.aggregate_results.kernel_transfer --root runs/sampled_value_20261221/ARM --strict` | Single | One job per completed arm, substituting `transfer`, `refinement` or `prior` |
| `scripts.aggregate_results.sampled_value_fetch runs/sampled_value_20261221/ARM/physical kernel` | Single | One each for the two follow-up arms |
| `scripts.aggregate_results.kernel_push_cues` | Single | Run once with no flag, once with `--refined`, once with `--prior` |
| `scripts.aggregate_results.kernel_path_audit` | 0–3 | All video checkpoints from all arms |

The direct and centered actors each train for three passes. The initialized actor also uses the 30 epochs needed for its starting network. The paired reports include per-fit work and training time. These times reflect different shared CPU nodes. No additional simulator outcomes were acquired.
