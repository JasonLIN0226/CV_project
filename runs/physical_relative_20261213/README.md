# Paired relative rotation

**F1 passed. E3 failed.** Full history helped physical decisions, yet a simple streaming controller recovered 94.8% of that gain. The tested causal reference recovered only 15.4%. Keep this task as a control and stop before F2.

Development only. Two disjoint PushT stations receive a single 16-way mirrored command. The goal is the difference between their turns. The late goal is equally likely to be −30°, −15°, 0°, 15° or 30°. A decision succeeds within ±4° if both pushes stay in bounds. This is a joint decision using two independent simulator replays. It does not establish transfer to coupled dynamics, unseen physical parameters or a pretrained world model.

## Does physical information matter?

| Open-loop decision | Success | Paired-family 95% interval |
|---|---:|---:|
| Best common command under matched interventions | 18.72% | 18.54–18.89% |
| Best command for each intervened physical state | 82.24% | 81.76–82.74% |
| Factual recent observations | 18.01% | 16.96–19.03% |
| Factual full-history features | 55.46% | 52.79–58.09% |
| Factual best command with measured outcomes | 82.19% | 81.01–83.23% |

Every one of the 576 geometry pairs at each of five goals lacked a common optimal action across all 36 interventions, including ties. Matched state information was worth **63.53 percentage points** [63.18, 63.88]. The fitted full-history planner beat the fitted recent-only planner by **37.45 points** [35.23, 39.59]. These compare two different distributions. A fitted planner gap also depends on how well the world model and planner use the available observations.

## What can a small summary preserve?

The strongest initial control stored 16 half-precision statistics per station, rounded at every update. It achieved **53.53%** [50.35, 56.33], recovering 94.8% of the fitted history gain. The gap from this control to the perfect-outcome ceiling was still 28.66 points [25.52, 32.07], so the early screen could not rule out qualification. Eight float32 statistics per station reached 45.81%, a fixed coverage rule reached 42.74% and a table of 16 predicted turns per station reached 39.86%.

The turn table and distribution-based planner use different estimators. The table commits to a circular mean per candidate before the final recent frames arrive. The distribution-based planner combines both stations' predictions after those frames arrive. Their difference cannot isolate the effect of compression alone.

## Does retaining a single response beat that summary?

| Bounded control | Open-loop success | Paired-family 95% interval |
|---|---:|---:|
| Causal overwrite reference | 23.78% | 21.17–26.77% |
| Same reference given goal before writing | 23.54% | 20.98–26.50% |
| First adjacent observation pair | 24.66% | 21.82–27.94% |
| Largest visible response | 23.10% | 21.31–24.95% |
| GRU with eight float32 values per station | 41.13% | 39.14–43.11% |
| Streaming summary with 16 half-precision values per station | 53.53% | 50.35–56.33% |

The causal reference stored one adjacent transition per station. It chose among 256 update rules using an inner training split. Each deployment faced a uniform late goal, with no future annotation when writing. Giving the rule the goal in advance changed success by −0.24 points [−0.72, +0.22]. This comparison is conditional on the limited rule class and the shared fitted world model.

The causal reference trailed streaming by 29.75 points [26.91, 32.53]. It fell short of both E3 requirements, 70% recovery and a 10-point gain over the strongest simple control. Full history beat streaming by only 1.93 points [0.20, 3.75]. Together these results suggest that cumulative responses across probes are useful. They leave open how well a different bounded representation or stronger world model could perform.

## Does visual correction change the decision value?

**The fitted history advantage shrank from 37.45 to 9.16 percentage points** [7.14, 11.09 for the corrected gap]. Every planner kept its original chosen command. During execution, the same visual controller withdrew both pushers when their relative turn approached or crossed the target. This preserves the 32-command budget per station while changing the continuation. No model was retrained to anticipate the correction.

| Policy with visual correction | All five goals | Nonzero goals |
|---|---:|---:|
| Recent | 74.91% | 68.63% |
| Causal overwrite reference | 74.70% | 68.37% |
| Half-precision summary | 82.65% | 78.31% |
| Full history | 84.06% | 80.08% |

The zero goal always succeeded through immediate withdrawal. Excluding that goal leaves an 11.44-point history advantage, still below 15 points. With correction, the causal reference was 0.21 points below recent [−1.32, +0.89 for causal minus recent] and 7.95 below streaming [−9.58, −6.32]. The measured ceiling under this continuation was 98.58%. Its action outcomes differ from the open-loop outcomes.

## Replay checks and costs

The initial [feedback replay](feedback-26494362.log) aborted after a full-length endpoint differed from the archive. The [verified rerun](feedback.json) reconstructed the original simulator warm-up and action order, reproduced all 3,072 full-length endpoints exactly and recovered every RGB heading. It checked every pre-withdrawal physical trace. Two of 22,970 station rollouts required the full archive sequence to restore the matching prefix. The corrected comparison in [the final receipt](e3.json) uses only the verified run, Torch jobs 26494675 and 26494708.

The [reset audit](restore.json) in job 26494806 isolated sensitivity to branch order. Both zero and original simulator seeds reproduced every endpoint in the original order. With either seed, reversing the order changed 3 of 3,072 endpoints, by at most 0.699° in turn. All 15,360 single-station and 46,080 relative success labels remained unchanged at ±4°. Preserve the original order and verify prefixes when using these archives for new controllers.

The [deployment audit](audit.json) in Torch job 26494563 reproduced all 8,640 choices in each of the causal and recurrent arms by explicitly stepping their bounded state. Across three seeds, the CPU audit used 1.24–1.34 seconds to write and form the causal features for all 192 development station histories, 0.27–0.32 seconds for response inference and consistency checks, and 0.14–0.16 seconds for joint planning. The corresponding GRU times were 0.43–0.44, 0.15 and 0.14–0.16 seconds. These are batched CPU costs excluding fitting, simulation and the common RGB pose extractor.

## Scope and records

All 64 training and 16 development pairs are disjoint by family. All six factual siblings per station are crossed, yielding 36 factual pairs per family pair. Every method sees RGB-derived poses and commands, and every deployment has the same four recent observations and incoming commands per station. The two fixed historical addresses have a combined limit of 64 bytes. The frozen world model, its empirical training-response distributions and transient computation are outside the persistent history budget. The simulator alone supplies physical labels for training and scoring. These task-specific world models are development controls.

Each interval resamples the 16 independent family pairs 20,000 times, holding seeds 17, 29 and 43 fixed. Goals and sibling variants are averaged within each pair. The development panel was reused from an earlier task and the best simple comparison was selected on that panel. Intervals are descriptive and conditional on those choices.

See the [initial protocol](plan.md), [F1 receipt](f1.json), [early control results](screen.json), [E3 protocol](e3_plan.md) and [open-loop results](open.json). Torch jobs 26494207 and 26494440 scored F1 and the open-loop E3 comparison. Reproduction uses the original `physical_qualification_20261212/multi` archives on Torch and the new `physical_relative_20261213` scratch directory for derived tables.

## Reproduction order

Submit the following batch scripts from the project root on Torch CPU nodes using the existing environment configured in `torch/cluster.sh`. The scripts write the named receipts and scratch tables in place.

1. Run [the initial screen](../../torch/physical_relative.sbatch). Only `E3_continue` in `screen.json` advances.
2. Run [the bounded references](../../torch/physical_relative_e3.sbatch) and [visual correction](../../torch/physical_relative_feedback.sbatch) in parallel. If the open scores finish first, submit `physical_relative_e3.sbatch --smoke` after both finish. This verifies the saved actions against the open scores and joins them to the feedback outcomes.
3. Run [the streaming deployment audit](../../torch/physical_relative_audit.sbatch) after the open scores and [the reset sensitivity check](../../torch/physical_relative_restore.sbatch) on the original archive.
