# Transfer from measuring one puck at a time to a joint collision

**The main missing observation was mass.** For the same outcome predictor, replacing estimated masses with true masses improved success by 16.85 points. Correcting friction alone changed it by −0.42. Precise gripper motion carried information about the load, but this information did not establish a ten-point advantage for selective memory. These are development diagnostics with hidden-parameter supervision for some training models. They establish neither a pretrained model result nor a novel memory algorithm.

## The decision

The [robot](collision.md) first slides the pucks separately at several commanded speeds. It must then choose one of 16 pushes on the nearer puck to put the farther puck at one of five distances. The joint interaction never occurs during exploration. Both pucks are in one modified FetchSlide MuJoCo scene. A 50 mm terminal radius, equal weights on the five distances and table limits determine success. [Replay and contact audit](collision_audit.md).

- The simulator executed 6,912 distinct joint development launches, with 5,891 puck collisions. Every one of the 8,347 successful action–goal outcomes required a collision. The hand never touched the far puck.
- The matching window consisted of four zero commands. Small residual motion remained after repositioning. None of the 1,296 train or development no-action replays scored a success. Five of 2,304 individual development calibration shots went beyond the center limit of the table. They were retained. No joint launch left the table.
- The best action shared across each matched family scored 65.88%. The best physical action for each state scored 84.07%. Their difference of 18.19 pp [15.51, 20.88] clears the matched F1 test. The effect of knowing the near profile given the far one was 7.22 points. The reverse effect was 10.46 points. For these comparisons the profile includes both mass and friction.

## What information is observable?

The [primary model](collision_model.json) uses one byte per calibration, including the puck, command and a forward displacement bin. With eight probes the fitted full-history policy scored 65.51% versus 51.67% for the training prior. The 13.84-point gain [10.56, 17.18] falls short of the 15-point criterion. With all 16 probes the gain was 13.70 points. Knowing both physical profiles raised this empirical model to 78.89%.

A [second diagnostic](impact_probes_report.md) predicts the two physical profiles and passes them through a fixed outcome model. This model additionally observes the current geometry at decision time. The inverse model uses training physics labels. All arms within that diagnostic receive the same geometry. Eight probes gave the following success rates.

| Sensor or information | Success |
|---|---:|
| Recent geometry only | 52.13% |
| Displacement tokens | 64.91% |
| Unquantized endpoint | 64.58% |
| Puck motion only | 64.58% |
| Gripper motion only | 60.97% |
| Both streams at 1 mm | 65.14% |
| Both at 0.1 mm | 71.34% |
| Both at simulator precision | 75.88% |
| True mass and friction with the same outcome model | 81.67% |

The [precision ablation](impact_probes_sensitivity_report.md) distinguished complementary signals. Puck motion alone estimated friction with mean absolute error 0.0017 but missed mass by 0.465 kg. Gripper motion alone missed friction by 0.0319 but mass by just 0.193 kg. Starting with both rounded to 1 mm, restoring only the gripper precision gained 10.28 points [8.61, 11.99]. Restoring only the puck gained 0.32 [−0.60, 1.34]. The [typical peak variation](impact_probes_scale.md) in gripper displacement across the three profiles was 0.073 mm. It would be unsafe to assume an ordinary video system observes this signal.

## Does the evidence survive a fixed byte limit?

**Two bytes.** A [virtual contact instrument](impulse.md) measured hand reaction during the single-puck calibrations. It is extra sensing, with its own within-trial integration cost. The writer still saw one byte per shot and could keep two. It spent two bits on travel and two on reaction, plus object and speed. At 0.1 N s axial resolution the [full reference](impulse_controls.json) reached 67.96%, passing the 15-point test over 51.67%. The causal pair scored 63.70% versus 63.61% for the two-byte GRU, a difference of 0.09 pp [−2.10, 2.30]. With 0.5 N s resolution the streaming estimate led the reference by 0.46 points. The [audit](impulse_checks.json) reproduced 18 GRU fits, 354,240 decisions and 231,552 candidate pairs. The signed compact sums often saturated with 16 probes.

Calibration of the world model itself mattered. The original kernel bandwidth was chosen for a full history and reused for two inputs. Switching from 8 to 16 observations appeared to cost the pair policy 5.05 points [−7.27, −2.87]. With [separate training-only bandwidths](bandwidth.md) for 2, 3, 8 and 16 inputs, the same change gave +0.83 [−1.06, +2.69]. Success at 16 rose from 58.66% to 66.25%. The GRU still reached 72.19%. [Results](bandwidth.json). Thus a world model calibrated only on long contexts can obscure the value of new observations.

The [one-byte probe using gripper displacement](proprioception.md) gave a similar result. At simulator precision the full-history improvement was 15.23 points. The causal pair scored 65.93%, ahead of a fixed one-per-puck speed rule by just 0.09 [−1.99, 2.13]. At 0.1 and 1 mm the full-history improvements were 14.81 and 13.01 points. [Scores](proprioception.json).

**Two complete motion records.** Each retained trial now includes a tag and both 26-tick traces. This is a separate, much larger memory budget. The same physical-parameter model as the unbounded diagnostic predicts all 16 action outcomes. The writer uses mean training geometry, since the current joint fixture is not yet visible. The [fixed subsampling control](thin_report.md) stores 12 measurements from each of the eight shots and refits the inverse, preserving the joint decision model. Results are success percentages.

| Precision | Bytes allowed | Full | Causal pair | Balanced speeds | Best pair with privileged outcomes | Fixed subsampling |
|---|---:|---:|---:|---:|---:|---:|
| Simulator | 834 | 75.88 | 71.99 | 69.81 | 79.68 | **77.82** |
| 0.1 mm | 210 | 71.34 | 69.07 | 68.52 | 79.35 | **70.88** |
| 1 mm | 210 | 65.14 | 64.07 | 64.63 | 77.08 | **64.91** |

The [privileged pair](rich.json) uses actual outcomes and may recover deleted records before selecting the same pair for all five goals. It is a ceiling for the specified two-record planner. At 0.1 mm the difference above subsampling is 8.47 points. At simulator precision, even the best physical action in the entire menu has just 6.25 points [4.63, 8.10] over the 776-byte sampling control. At 1 mm the fitted history gain falls below 15. None of the three formats qualifies.

The [experiment design](rich.md) counts assigned object and command addresses as part of memory. Full history, early goal, privileged action access and the sensing changes are separate diagnostics. All uncertainty intervals resample 48 whole development setups with all nine combinations of physical profiles and all goals grouped. Results do not adjust for the many development comparisons.
