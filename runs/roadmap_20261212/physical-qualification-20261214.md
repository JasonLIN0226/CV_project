# Physical qualification update · December 14

**F1 found useful physical histories. No tested design has cleared E3.** The later selector training and confirmation steps remain gated by the [written protocol](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification). The new work tests robot simulators used in prior methods and preserves the earlier [PushT outcomes](physical.md). It does not replace the original roadmap snapshot.

**[New FetchPush task](../physical_fetchpush_20261214/README.md).** The robot must position and turn an unmarked cube. Moving the mass inside the cube lifted the measured decision value of knowing the hidden state from 11.44 to 33.30 points. Two saved trials recovered 92.89% of the observed history benefit, but the lead over a two-byte GRU was just **1.48 points [0.68, 2.30]**. Even selecting the best records with knowledge of the outcomes could add only 6.82 points over the GRU with the same yaw-based action decoder. [Example trajectories](../physical_fetchpush_20261214/poses.png) · [All 24 recurrent fits](../physical_fetchpush_20261214/gru.md).

**The clearest result is a limit on the benefit of selection.** On [48 fresh two-puck setups](../physical_fetch_20261213/replication_results.md), recent observations scored 49.17%, retaining two trials scored 65.09% and accumulating evidence about mass and friction in 146 bytes scored 76.62%. The best of all 16 physically executed releases scored 81.06%. Even perfect action choice could add only **4.44 points [3.24, 5.74]** over that compact control. This repeats the [original 4.07-point gap](../physical_fetch_20261213/length_results.md). It rules out a ten-point lead for any selector on this particular action table, independently of its world model.

Gripper measurements were unusually precise. Adding 0.05 mm of simulated noise cut the compact result to 67.31%. A [follow-up using the known noise distribution](../physical_fetch_20261213/replication_results.md#does-a-small-sensor-error-erase-the-benefit) recovered 8.09 points. The final 75.40% still leaves only 5.66 points to perfect action choice. The calibration needs high-resolution training measurements.

## Which environment is closest to existing methods?

| Simulator | Overlap with published work | What was run |
|---|---|---|
| **LIBERO-Goal** | [OpenVLA](https://github.com/openvla/openvla#libero-simulation-benchmark-evaluations), [RM-WAM](https://arxiv.org/html/2610.15305) and [HiMem-WAM](https://arxiv.org/html/2606.10363) use LIBERO. | The released Panda plate-to-stove task, friction variants and a stricter placement question. Includes camera observations, alternative control policies and actual simulator replays. |
| **FetchPush** | [OpenAI Robotics](https://arxiv.org/pdf/1802.09464) and [multi-step HER](https://arxiv.org/pdf/2102.12962) use earlier versions of [FetchPush](https://robotics.farama.org/envs/fetch/push/). | The v4 arm and cube with a new pose goal, unmarked mass distribution and 16 possible contact commands. |
| **FetchSlide** | [Multi-step HER and MMHER](https://arxiv.org/pdf/2102.12962) use Fetch tasks including Slide. The [official environment](https://robotics.farama.org/envs/fetch/slide/) specifies the puck, arm and distance reward. | MuJoCo robot launches, including heterogeneous surfaces, asymmetric loads and a physical collision of two pucks in one scene. |
| **PushT** | [DINO-WM](https://arxiv.org/pdf/2411.04983), [LeWorldModel](https://arxiv.org/pdf/2603.19312v1) and [Diffusion Policy](https://arxiv.org/pdf/2303.04137) include PushT. | The six earlier development screens and budget studies are preserved. |

These examples establish reuse by other methods. They do not rank benchmark popularity. We separate native outcomes from all altered setups. Experiments are [development controls](physical-environment-evidence-20261213.md), not official leaderboard scores or a comparison of trained selectors on a pretrained video model.

## What prevents qualification?

| Setting | No history → full | Feasible causal memory | Strong alternative | Conclusion |
|---|---:|---:|---:|---|
| [LIBERO, original goal across frictions](../physical_libero_20261213/e4/README.md) | 75.0 → 75.0 | — | Recent RGB | Full history did not improve the measured native success rate. |
| [LIBERO, precision and interrupted strokes](../physical_libero_20261213/e4/README.md) | 25.0 → 41.7 | 39.5 | 44.4, 288-byte summary | Even the best two RGB frames with outcomes known add only 4.17 points over that summary. |
| [FetchPush, balancing an off-center load](../physical_fetchpush_20261214/README.md) | 33.8 → 65.5 | 63.3 | 61.8, two-byte GRU | Recent geometry leaves the hidden arrangement ambiguous. The recurrent alternative recovers most of the useful history. |
| [FetchSlide, new in-range resets](../physical_fetch_20261213/transfer_audit.md) | 27.6 → 68.8 | 67.6 | 64.6, two-byte GRU | The 3.07-point advantage drops to 2.46 on smoother surfaces and reverses to −2.77 on rougher ones. |
| [Two-puck collision, endpoint tokens](../physical_fetch_20261213/collision_results.md) | 51.7 → 65.5 | — | — | Displacement reveals friction, but the mass estimate is poor. |
| [Collision, two complete 0.1 mm records](../physical_fetch_20261213/collision_results.md) | 52.1 → 71.3 | 69.1 | 70.9, fixed samples | The best exact pair shared across goals with the frozen decoder reaches 79.35%, up 8.47 points [6.53, 10.46]. The population margin remains uncertain. |
| [Collision, 80 probes on fresh setups](../physical_fetch_20261213/replication_results.md) | 49.2 → 65.6 | 65.1 | 76.6, accumulated likelihood | The compact control uses all probes and a different mass estimator. It beats both the full-history mean and a two-probe control that shares its decoder. |

The development thresholds require at least 15 points of history benefit, causal recovery of at least 70% of that benefit, and a lead of at least ten points over the strongest eligible simple alternative. The table lists tested alternatives. A single decisive failure suffices to screen a configuration out. A positive result would require the complete panel.

Compare success percentages **within** a row. The first two LIBERO comparisons use recent RGB. The single-puck transfer and endpoint comparisons use a training prior given only the goal. A [separate collision check with visible geometry](../physical_fetch_20261213/impact_probes_report.md) found a 12.78-point gain over recent inputs. The higher-resolution collisions include visible final geometry. The GRU has its own trained decoder. Actual physical action ceilings and best-subset ceilings apply only to their measured cases and defined controllers.

## What the failures taught us

1. **Two useful sensors can outperform more samples of one sensor.** In the [paired diagnostic](../physical_fetch_20261213/impact_probes_sensitivity_report.md), starting with 1 mm observations and restoring just the gripper's precision improved success by 10.28 points. Restoring only the puck's precision improved it by 0.32. Both arms used the same outcome model and training-only physical labels. The [actual gripper differences](../physical_fetch_20261213/impact_probes_scale.md) were typically much smaller than one millimeter.
2. **Score the world model at the memory lengths it actually sees.** With a kernel selected for the whole history, eight extra observations appeared to hurt two-record performance by 5.05 points. [Training-only recalibration](../physical_fetch_20261213/bandwidth.md) turned that into an inconclusive +0.83. A recurrent summary gained 8.58 points from the same additional probes.
3. **Test what the control policy can see before the last intervention.** [Contact feedback](../physical_fetch_20261213/servo_results.md) beat a precommitted motion by 6.59 points under the same two-stage command set. The puck had moved at most 19 mm when that controller had to act. The next surface was 155 mm away.
4. **Test goal disclosure on every method.** [Revealing the goal at the beginning](../physical_fetch_20261213/goal_time_results.md) improved two-record projection by 0.52 points and the strongest simple rule by 4.52. At [five calibration probes in the collision experiment](../physical_fetch_20261213/five_bound.md), even a privileged choice of the retained trials for each individual goal missed the required margin under both tested decoders.

[FetchPush experiments and reproduction](../physical_fetchpush_20261214/README.md) · [FetchSlide experiments and reproduction](../physical_fetch_20261213/README.md) · [LIBERO experiments and visual timeline](../physical_libero_20261213/README.md) · [Prior physical results](physical.md)
