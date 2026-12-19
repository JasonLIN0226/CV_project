# When the robot must remember before it moves

**Two records from camera observations beat even perfect physical information arriving after the first stroke.** Success was 65.09% versus 57.81%, a paired gain of **7.28 points [6.15, 8.38]**. With 6 mm of placement variation in either direction, the gain was **5.26 [4.22, 6.27]**. A two-byte recurrent model also clears this bound. The experiment establishes value for earlier information under the tested menu. The evidence for a particular retention algorithm is weaker.

![Rendered calibration pushes and the value of early information](camera.png)

[Task and hypotheses](protocol.md) · [Controller comparison](tables.md) · [Mechanical audit](audit.md) · [Reproduction](reproduction.md) · [Longer streams](stations.md)

**The longer task also favors compact memory.** After 64 interleaved calibration pushes, a [three-bit response estimate](compact.md) per package with a [learned action model](decision.md) scores 64.01% versus 52.35% without history. A GRU with the same storage scores 63.61%. The [exact three-bit optimum](capacity.md) reaches 72.93% if given a complete response map of the fixture in advance. Even perfect action choice leaves only 9.08 points above the fitted filter on this development bank. This closes the broader question left open by the earlier restricted bound.

## What makes the first choice consequential?

A FetchPush-v4 robot pushes a package containing an unmarked off-center weight. It observes eight calibration pushes from two sides. Only then does it learn which face will be presented and the requested final rotation. During delivery the robot first chooses one of four directions. Six ticks later a feedback controller can choose any of four continuations. All 16 combinations were executed from the same restored state of the arm and package. The two strokes run continuously. Calibration trials use resets.

For each fixture, presented face and request, let U(h,i,j) be the binary result of first direction i and continuation j in hidden configuration h. Delivery requires a final pose within 30 mm and 10° of the target, upright and within the workspace. The 18 equally likely settings cross nine insert locations and two surface frictions. The initial observation and actions are matched across them. Three physical ceilings follow.

| Information available | Optimal success for this menu |
|---|---:|
| Best common command, max over i and j of mean U | 47.27% |
| Perfect information after commitment, max over i of mean over h of max over j of U | 57.81% |
| Perfect information before commitment, mean over h of max over i and j of U | 73.09% |

The second expression gives a robot without history the best initial direction, even granting the fixture distribution, followed by a perfect choice for the actual hidden setting. No policy using just the common recent observations before tick six can do better on this table. Randomizing the first choice gives a mixture of these values. A different action menu or a chance to react earlier could change this bound. [All four tolerance settings](audit.md) show a substantial penalty for learning the physics late.

## Can the robot recover that information?

A fixed task-specific world model estimates success for each command from a variable set of earlier measurements. We trained it from measured outcomes on 96 separate fixtures. The projection rule evaluates each possible remaining pair under that model. At overflow, it keeps the pair whose induced actions score best under all three currently available records, averaged over all ten possible requests. It discards the other record permanently. It uses 25 model evaluations including the final query. It is a feasible causal reference. The small GRU learns its own outcome decoder and rounds both state coordinates to single bytes at every step.

| Calibration channel | Full | Projected pair | GRU | Pair minus GRU, points [95%] |
|---|---:|---:|---:|---:|
| Angle sensor | 66.77% | 65.30% | 65.60% | −0.30 [−0.68, +0.07] |
| RGB camera | 66.60% | 65.09% | 65.05% | +0.04 [−0.34, +0.43] |
| Angle sensor, varied placement | 65.91% | 63.64% | 64.74% | −1.10 [−1.53, −0.66] |
| RGB camera, varied placement | 65.24% | 63.07% | 64.18% | −1.11 [−1.67, −0.56] |

Recent geometry alone scored 45.36%. A fitted controller that observes the initial setup and measures motion after six ticks scored 50.51%. The calibrated policies commit to both strokes before moving. The comparison with the perfect late controller deliberately favors the no-history side. Even with eight compressed trials instead of two, the full model uses the same sensor.

The camera experiment re-executed all 6,912 development probes and estimated yaw from RGB. Each stored record contains the command including face and the measured turn, four bits each. The [camera rule](camera.md) knows the object's appearance and camera geometry. It receives no simulator segmentation, pose, load location or physical parameter. It matched the instrument's quantized response on 92.95% of probes. The median absolute angular discrepancy modulo 90° was 0.18°. The selector does not store raw images. The [placement extension](reseat.md) independently perturbed both horizontal coordinates by up to 6 mm before each probe, with a fresh set of 6,912 camera observations. All models and delivery outcomes remained fixed.

## Why did the recurrent state pull ahead?

Changing the placement reduced success by 2.02 points for the pair and 0.87 for the recurrent model. The difference in changes was **−1.15 [−1.86, −0.47]**. The pair switched which calibration commands it saved on 69.6% of histories. Switching can compensate for poor measurements. If we keep the original commands and substitute their perturbed measurements, success drops to 62.31%. Reselecting on that stream raises success to 63.07%, recovering **0.76 points [0.23, 1.25]**. The reverse substitution produces a different contrast. The [crossed diagnostic](selection.md) finds a 2.61-point interaction, so changing record IDs and changing content cannot be interpreted as independent effects. Those diagnostic substitutions require retrospective access.

What physical information matters? In the camera condition, replacing the calibration evidence with a donor drawn independently along the lateral load axis reduced pair success by **24.77 points [23.65, 25.88]**. Replacing the longitudinal coordinate cost 1.79 points and replacing friction cost 7.84. The axes swap when the package is turned. The analogous GRU effects were 24.58, 1.95 and 7.26. These are losses from potentially misleading memories, which can exceed the gain over no memory. They are not additive. [Interventions and controls](interventions.md) · [Full paired estimates](tables.md)

## Why this task stops before selector training

The [roadmap](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) requires 15 points of history benefit, recovery of 70% of that benefit by the causal memory and a lead of ten points over the best simple control. Even in the varied-placement camera condition history gained 19.88 points and the pair recovered 89.1%. The GRU scored 64.18%. Even perfect action selection could improve on it by only **8.91 points [8.11, 9.75]**. Restricting the oracle to two observations with this frozen world model leaves just **5.71 [5.11, 6.37]**. All four tested tolerances miss the last criterion. We preserved these negative results and did not fit an RL selector on this task.

When the package identity also arrives late, the [multi-station study](stations.md) interleaves up to 64 measurements. The shared budget increases from 16 to 24 bits to include station keys, then stays fixed across station counts. At four stations a compressed GRU using six bits per station scored 63.42%. The best two raw records with hindsight reached about 59.4% under the set model. Granting three records with free addressing raised the estimate to 63.62% in the sampled mixtures. This sensitivity limits the claim about representation. [Exact distribution and bounds](exact.md) · [Addressing](address.md)

**[Feedback at eight stations](feedback_results.md)** resolves the remaining question in the exact study. A three-byte recurrent control with a calibrated decision head and one correction scored 61.81%. An ideal two-record controller with station-local retrieval has at most 4.52 points of room above it. Even with three free-address records that margin is only 7.30 points. We verified 192 of these deliveries by executing the two-stage policy in MuJoCo.

All intervals resample 48 independent development fixtures 20,000 times, holding siblings, both faces, requests and fitted seeds together. They condition on the tested models and are exploratory. The original simulation recorded 103,680 calibration and delivery trajectories across both splits. We reproduced 480 selected deliveries exactly, including recomputing the reactive choice at the branch. These are replays on the same sample. The changes to physical properties, resets and goals make this a controlled simulator study. No official benchmark performance, pretrained-model transfer, RL advantage or held-out confirmation is claimed.
