# Can a robot remember which side of a table will stop a puck?

**TL;DR** Two retained shots improved success by 20.36 points [17.01, 23.91] over the best common command on a split table. [Tilting the seam](#when-the-useful-records-depend-on-the-world-model) revealed that the same change to retention can help one world model and hurt another. A compact two-byte estimate remained competitive, so the [E3 qualification requirement](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) is unmet.

![Recorded shots on straight and tilted material seams with paired delivery scores](tracks.png)

## Why earlier launches matter

In modified Gymnasium Robotics FetchSlide-v4, a robot slides a puck across an unmarked table. The first 95 mm of material are identical. Beyond that point the two sides can differ, and each can change friction again at 290 mm. The robot makes eight calibration shots with different speeds and steering directions. Only after it has stored its evidence does it learn which of eight target positions to hit. Each placement asks for a particular side and distance. A successful shot must land within 50 mm of the 3D goal and avoid workspace violations. The motion table permits 16 distinct releases. The gripper and puck are reseated before every shot.

The initial pose, actions and observations match across nine friction settings in each fixture. The first four control ticks of **every candidate** are identical across matched settings. The earliest difference in measured traces is at tick five. Consequently even a controller given the fixture-specific statistics and feedback through tick four can do no better than the best common release in this menu. On 87.11% of fixture and goal pairs no action is optimal across all nine settings, allowing ties. Choosing the best command with advance physical knowledge improves on the common release by 41.28 points [38.54, 44.27]. This bound applies to the same 16 releases. A controller allowed later corrections or new actions could do better.

## Which strategies worked?

The projected pair observes only the two saved bytes and the new one at each overflow. Each byte identifies the tested command, its displacement octile and lateral drift sign. The projection chooses the pair whose actions most closely preserve the estimated success of the three available probes averaged over late goals. The trained empirical world model uses observed action outcomes. Deployment uses only retained records, public geometry and the revealed goal. It chose a separate prediction for each steering direction in training validation. The GRU has a separately fitted head. This experiment is a qualification screen with instrumented observations, with no new learned selector or pretrained video model.

On the straight seam, all eight records beat the fitted geometry-only controller by 41.58 points [37.89, 45.18]. The projected pair recovered 82.15% of that benefit. Its lead over FIFO was 12.98 [8.51, 17.58] points and over random retention was 10.46 [7.73, 13.41]. Measuring one middle-speed command per side reduced the lead to 0.56 [−1.91, 3.21]. The two-byte GRU scored 64.89%, 63.50% and 63.93% for seeds 17, 29 and 43. The pair averaged 0.65 points below that recurrent controller [−2.95, 1.91].

The strongest simple alternative was a streaming belief. It maintains a one-byte estimate per steering direction by projecting the updated distribution over plausible training responses onto a shared dictionary. Its 1.13-point advantage over the pair was inconclusive. Even choosing a subset retrospectively from all 37 possibilities using the actual outcomes reached 72.61%, a margin of 8.03 points [4.95, 10.98] over the belief control. One subset had to serve all late goals. This rules out a ten-point win **on this development table under the stipulated raw-record interface and frozen decoder**. The population interval includes ten. Knowing the goal before choosing the subset raised the optimistic ceiling to 79.08%. In contrast, the feasible goal-informed projection reached 65.41%, up 1.95 points [−0.48, 4.38] over the same projection with a late goal.

## When the useful records depend on the world model

![On the tilted seam the effect of changing which records to keep reverses with the deployment world model.](interaction.png)

**On the tilted seam, changing the forecast used for writing improved success by 3.73 points [1.39, 5.99] with one deployment model and reduced success by 6.03 points [3.43, 8.81] with the other.** Each forecast uses the same corresponding layout’s training launches, command bins, geometry and bandwidth. The split model predicts a given action from earlier probes with that steering sign. The joint model uses both signs. We crossed the model used to decide which two records to keep with the model that uses those records to choose an action.

| Hidden seam | Model used for writing | Split deployment | Joint deployment |
|---|---|---:|---:|
| Straight | Split | 63.45% | 63.41% |
| Straight | Joint | 63.59% | 63.76% |
| Tilted | Split | 64.93% | 62.33% |
| Tilted | Joint | 58.90% | 66.06% |

The interaction is the change in success from switching writes to joint with joint deployment, minus the same change with split deployment. It is **9.77 points [6.99, 12.63]** on the tilted layout, compared with 0.22 [−0.69, 1.17] on the straight layout. The paired increase is **9.55 points [6.77, 12.46]**. The direct difference between the two matched systems on the tilted layout is just +1.13 points [−1.48, 3.78]. This shows how an apparently small performance difference can hide a strong dependence on which records each model receives.

One clue comes from the retained directions. Among the 95 tilted histories where the joint writer chose two records with the same steering sign, the joint deployment model improved on the split model by 15.0 points. The split model then has no record from the other direction. Among the 82 same-sign pairs picked by the split writer, that switch instead reduced success by 9.30 points. These groups are selected by the writers themselves and differ in composition. They do not establish a mechanism in isolation.

[Exploratory cross design](cross.md) · [Matched scores](cross.json) · [Independent replay of 1,152 retained pairs and 18,432 action choices](cross_audit.json)

## Why the spatial intervention matters

We tilted the material divider by a slope of ±0.10, fixed within each reset, keeping the four friction values, arm, probe schedule, action sequences, initial conditions and goals unchanged. All 6,912 four-tick development prefixes were identical across layouts. With the original frozen system, projected-pair success fell by 2.43 points [0.26, 4.69]. Recalibrating on the tilted training layouts raised it by 5.03 [2.26, 7.73] to 66.06%. This recalibration changes the training profiles, sensor thresholds and forecast together. The cross above isolates the forecast’s treatment of steering direction.

To test the effect of correct history we replaced a memory with one from a donor with the same fixture, action schedule and other surface. The donor’s changed surface was drawn uniformly, including the true surface one third of the time. No actual delivery conditions changed. The values below are the loss in success, in points. The material on the target’s side is defined at the join’s pivot. On a tilted seam an action may traverse both materials.

| Layout and fitted model | Replace target-side evidence | Replace opposite-side evidence |
|---|---:|---:|
| Straight, original | 34.69 [32.15, 37.21] | 0.00 |
| Tilted, original frozen | 26.04 [23.48, 28.43] | 7.65 [6.24, 9.04] |
| Tilted, recalibrated | 29.34 [26.81, 31.68] | 11.11 [9.72, 12.51] |

The zero average in the straight case needs care. Forced replacement of the opposite side still changed 7.55% of selected commands. Only 0.66% of the action and target combinations at fixed fixture and target-side profile changed success across opposite-side materials. This sensitivity rose to 9.37% after tilting. With the frozen writer and model, forced replacement then changed 39.02% of actions. The experiment demonstrates increasing physical relevance of the other side.

## Does the harder environment qualify?

| Success (%) | Straight | Tilted, original frozen | Tilted, recalibrated |
|---|---:|---:|---:|
| Best fitted no-history control | 29.30 | 31.42 | 34.68 |
| Best common command, privileged | 43.10 | 45.36 | 45.36 |
| All eight records | 70.88 | 68.53 | 69.23 |
| Causal projected pair | 63.45 | 61.02 | 66.06 |
| Middle per side | 62.89 | 62.72 | 65.10 |
| Goal coverage | 61.85 | — | 66.15 |
| Two-byte belief | 64.58 | 62.11 | 63.32 |
| Two-byte GRU | 64.11 | — | 65.35 |
| Best retrospective shared subset | 72.61 | — | 77.69 |
| Best physical action | 84.38 | 85.85 | 85.85 |

On the tilted layout the recalibrated projection recovers 90.83% of the fitted history advantage and beats the best common command by 20.70 points [17.58, 23.78]. The best simple alternative keeps two records whose individual estimated gains cover as many late targets as possible. Its difference from projection is inconclusive. Projection minus coverage is −0.09 [−2.00, 1.78], and projection minus the GRU is +0.71 [−1.37, 2.84]. The GRU scored 66.32%, 63.24% and 66.49% for the three seeds. Even the optimistic subset bound leaves 11.55 points [9.90, 13.41] over coverage, so the ten-point requirement remains open mathematically. **The actual policy fails that requirement on both layouts.**

A [privileged decoding check](decoder.md) holds the two chosen records fixed and grants the controller each fixture's true response table conditional on those bytes. It could reach 83.72% on the straight seam and 85.16% on the tilted seam. The corresponding unrestricted calibration observations allow 84.38% and 85.76%. A fixture-specific decoder has access to information unavailable on deployment, including the distribution of hidden alternatives in each fixture. In this finite bank it can capitalize on nearly unique observation codes. These ceilings are not estimates of what additional training could recover. [Conditional bounds](decoder.json)

## Evidence and limits

- [Protocol](protocol.md) · [Scoring design](scoring.md) · [Straight results](scores.json) · [GRU](gru.json) · [Tilted intervention](diagonal.md) · [Tilted results](diagonal_scores.json) · [Reproduction](reproduction.md)
- [Straight audit](audit.json) · [Tilted audit](diagonal_audit.json) · [Straight live reconstruction](live.json) · [Tilted live reconstruction](diagonal_live.json). All 576 online reconstructions reproduced the two records, requested command and entire delivery trajectory from the counterfactual evaluation.
- The study used 48 training and 32 development resets with nine hidden alternatives and eight goals. The same resets appear in both layouts. The intervals are 20,000 paired whole-reset bootstrap draws, conditional on fitted models. The spatial change and model cross are exploratory follow-ups, with no multiplicity correction or independent confirmation. There are eight memory writes over 208 calibration ticks. The results concern a modified robot simulator, a fixed command set and reset-separated probes. They do not establish long-horizon RL performance or a learned selector advantage.
