# PushT with unmarked friction and mass distribution

**History matters for choosing a push. A 64-byte response summary already captured the benefit.** In the oblique menu the fitted full-history model gained 27.08 success points over recent observations, paired 95% interval [23.82, 30.17]. The 64-byte summary was ahead of full history by 0.35 points [−0.62, 1.32]. This is a development screen with a geometry extractor and supervised action-outcome models. It does not evaluate a learned memory selector or transfer from pretrained vision features.

[Design](protocol.md) · [State and restoration receipts](development_fresh.json) · [Paired scores and costs](development_fresh.score.json) · [Simulator correction](replay.md)

## What changes the decision?

| Success or value in percentage points | Oblique, primary | Straight, separate control |
|---|---:|---:|
| Matched state advantage | 32.90 | 39.22 |
| Additional value of friction given center of gravity | 0.087 | 0.017 |
| Additional value of center of gravity given friction | 32.76 | 39.22 |
| Factual recent-only success | 50.90 | 45.49 |
| Factual full-history success | 77.99 | 77.88 |
| FIFO | 51.77 | 46.56 |
| Random | 65.10 | 62.53 |
| Fixed clocks | 67.92 | 65.63 |
| Largest visible movement | 63.82 | 63.30 |
| Temporal coverage | 75.87 | 75.14 |
| Streaming response statistics | 78.33 | 77.50 |
| Factual best possible open-loop action | 86.46 | 85.94 |

Changing friction shifted the angle by 4.48° on average for oblique pushes and 0.98° for straight pushes. The full-history classifier could identify friction 68.75% of the time versus 51.56% for recent-only. Identifying that property had little additional decision value once center of gravity was known. When several pushes attain the same maximum success, a common optimum can survive substantial changes in individual action outcomes. The [independent branch audit](diagnostic.md) found a shared optimum in 2,875 of 2,880 oblique cases. Acting under a wrong point estimate of friction with uniformly broken ties cost 27.30 success points. Almost all of this loss arose even when a common optimal action existed.

The state advantage uses all six equiprobable alternatives at each matched geometry and goal. The three values are separate conditional contrasts, so they need not add. All fitted models use factual trajectories only. They receive poses extracted from RGB and commanded waypoints. The unbounded model also receives trajectory statistics. The streaming baseline updates sixteen float32 physical-response statistics. It requires domain knowledge but no hidden parameters, privileged telemetry or instance labels at deployment.

## Qualification and reproducibility

The remaining open-loop headroom over streaming is 8.13 points [5.31, 11.15] on the primary menu and 8.44 [5.49, 11.77] on the straight control. The point estimates preclude the required ten-point advantage for any causal selector under these menus on this sample. The intervals still include ten points. Per the declared stop rule, no extra causal search, recurrent or reactive fits were needed. This bound applies only to the original open-loop commands.

[Collection](../../scripts/evaluate/physical_friction.py) used 128 training families and 32 development families. No training families were rejected. Development seed 2026925026 failed the joint prebranch check. Each family contributed all six siblings, and all three probes made contact in every retained episode. The 192 development trajectories contributed 1,152 counterfactual states with identical recent inputs. The final run verified zero maximum endpoint discrepancy on the repeated check branch. The menus used 61,440 action executions in total across training and development, excluding verification calls. No reserved data were used.

Torch job 26494326 collected the [original histories](development.families.json). Two attempts stopped on a strict restoration check. A fresh simulator per candidate fixed the problem without changing data or thresholds. Jobs 26494787 (tests), 26494788 (replay) and 26494789 ([scoring](../../scripts/evaluate/physical_friction_score.py)) completed with the [launcher](../../torch/physical_friction.sbatch). Use its smoke, collect and score modes in sequence with the original manifest. The reused histories or their deterministic reconstruction feed the final replay. The paired intervals average over three fixed fit seeds and resample 32 families 20,000 times.
