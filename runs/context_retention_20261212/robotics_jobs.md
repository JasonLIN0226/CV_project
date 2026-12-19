# Torch development runs, December 12

The first two studies create new simulator observations. The household studies replay the same 120 physical transitions recorded by [AI2-THOR job 26332756](../room_feedback_20261211/execution.json). The A6 comparison uses cached forecasts. The table records submissions. Follow the linked reports for measured outcomes.

| Study | Slurm IDs | Outputs and checks |
|---|---|---|
| PushT moving payload | 26418206 | [Nine isolated checks and 36 pushes](../physical_qualification_resolution_20261212/README.md). Numerical stability and correctness are separate criteria. |
| Panda pull | 26418531 | [64 shared prefixes and 116 executed pulls](../door_replication_20261212/README.md). Five frozen policies. |
| AI2-THOR direct DP | 26418446, report 26418447 | [Results](../room_exact_dp_20261212/README.md). Check the DP value and gradient against all 19,683 possible deletion paths on a test case and reproduce five archived controls per fit. |
| AI2-THOR calibration | 26418739, report 26418801 | [Results](../room_exact_dp_calibrated_20261212/README.md). Six fits verified raw paths, historical scores and calibrated controls before changing training costs. |
| PushT annotation-free A6 | check 26418209, fits 26418210, report 26418211 | [Protocol](../acquisition_warm_20261212/protocol.md). The preflight passed for all six paired inputs. GPU fits and the dependent report are separate jobs. |

Both household studies index cabinets and drawers by 0–2 and switches and appliances by 3–5, with seeds 17, 29 and 43 in order. The first attempt at the raw study (26418207) looked in the parent of the GLX corpus. All six workers stopped before training with a missing checkpoint and the scheduler cancelled report 26418208. The corrected launcher reads the original GLX files. It leaves the earlier data, readers and selector checkpoints unchanged.

The [original-reader PushT GPU jobs](../optimization_pusht_20261212/jobs.json) retain their L40S requirement. Torch accepted up to two concurrent tasks for the delay arrays. Attempts to expand the eligible partition list or shorten requested time returned scheduler errors. No replacement fits were submitted for those arrays.

## Direct comparisons of trained retention policies

| Study | Slurm IDs | Checks |
|---|---|---|
| AI2-THOR, common random start | 26419491 imitation, 26419504 REINFORCE, 26419782 check, 26419662 report | [Protocol](../room_learned_comparison_20261212/protocol.md). Two tasks, three seeds, two feedback schedules and two reader conditions for each competitor. Every worker replays existing DP paths. |
| AI2-THOR, common supervised start | 26419775, report 26419792 | [Paired results](../room_learned_comparison_20261212/warm/README.md). Same matched factors, starting from the same supervised policy in all three arms. |
| Reader sensitivity | 26420119 | [Analysis](../../scripts/aggregate_results/room_learned_diagnostics.py) compares differences within each kitchen. This analysis was added after inspecting the supervised-start panel. |
| PushT, original reader | 26419569 interim, 26419571 full | [Interim report](../pusht_learned_comparison_20261212/interim/README.md). The full report depends on the two remaining matched seed-43 GPU fits 26368989_14 and 26368989_17. |

The scheduler rejected an initial request to exclude two nodes on the warm-start array. The accepted job used the default CPU scheduling policy. The first reader-sensitivity submission with both reports as dependencies was rejected. After verifying the completed supervised-start report on disk, we submitted with only the pending random-start report as a dependency.
