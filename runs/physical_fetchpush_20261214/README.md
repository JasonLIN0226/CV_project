# FetchPush · remembering how an unmarked cube turns

**A shift in balance makes the right push depend on history. A two-byte recurrent model recovers nearly as much as selecting two trials.** The causal reference scored 63.29% versus 61.81% for the recurrent model, a lead of 1.48 points [0.68, 2.30]. The full history scored 65.54%. Even a selector allowed to retrieve any two trials with knowledge of all outcomes falls short of the [ten-point criterion](../../docs/context-retention-for-pretrained-world-models.md#e3-task-qualification) with this decoder.

![Fetch robot and cube trajectories for three hidden mass distributions under the same command](poses.png)

The example shows the first development setup and first calibration command at the median tested friction and mass. Changing only the mass distribution produced a large turn in opposite directions. The explanations of the hidden arrangements are for the viewer. The controller sees only its command and the measured response.

## How the decision changed

We varied the speed and lateral direction of a FetchPush-v4 stroke. A request specifies moving a 50 mm cube forward by 100 mm within a 50 mm radius while ending upright and within 10° of one of five target yaw angles. The robot commits to one of 16 commands. It measures eight trial launches before learning the requested angle. Every probe and candidate starts at the same restored fixture, so calibration can include the eventual action. The goal is a modified placement task. This is a development result on a controlled variant of the [FetchPush simulator](https://robotics.farama.org/envs/fetch/push/).

1. **Uniform cube.** With three masses crossed with three frictions, the best action chosen separately for each true state gained only 11.44 points [9.40, 13.52] over a common choice. Translation alone gained 6.48. Halving the tolerances separately and jointly still left every measured state gain below 15. [Physical audit](physics.md) · [Precision screen](precision.json).
2. **Hidden mass distribution.** Keep the same total masses and surfaces, but independently vary the distribution of mass. The cube is uniform or has an internal slab on either side. Its center moves by 14 mm in either direction. A single choice per setup and goal scored 37.21% versus 70.51% when the full state was known. The **33.30-point gain [32.24, 34.35]** clears F1. In 239 of 240 setup–goal groups, no action was optimal under all 27 alternatives, including ties. [Insert audit](insert_physics.md).
3. **Observable evidence.** Four recent frames give a matched initial state. A predictor using recent geometry scored 33.84%. With the yaw sensor, full history gained 31.70 points and the irreversible two-record rule recovered 92.89% of that gain. The fitted gap includes estimation error in both models. It differs from the exact F1 state comparison.

## Why the benchmark still fails E3

Each input contains a four-bit command and a four-bit measured response. The yaw sensor uses 7.5° increments and an invalid state. The coarse sensor reports the nearest orientation class and whether placement was valid and within range. Both require a body-frame orientation measurement. The symmetric cube's mass and the requested goal are hidden during writes. There is no RGB-only performance claim. The current measurement, two persistent bytes and a common clock are available to each bounded writer. The recurrent model has its own trained decision head. Shared model storage and inference costs differ.

| Primary measurement | Recent geometry | Full | Causal pair | Two-byte GRU | Lead over GRU, points [95%] | Maximum shared subset |
|---|---:|---:|---:|---:|---:|---:|
| Yaw | 33.84% | 65.54% | 63.29% | 61.81% | +1.48 [0.68, 2.30] | 68.63% |
| Coarse pose | 33.84% | 63.64% | 62.64% | 62.26% | +0.38 [−0.45, 1.16] | 67.96% |

The reference tests the three possible deletions with the frozen model and selects the pair whose induced commands have the best forecast under all three records. Each overflow requires four model evaluations. It makes 25 evaluations including the final query. It is a fixed decision rule. The GRU does eight recurrent updates and one final decision. These are qualification controls. No RL selector was trained on these failed configurations.

A useful explanation is that knowing the mass arrangement alone accounts for **25.66 of the 33.30 state points** in a privileged analysis. A small state can plausibly summarize much of the useful evidence. That calculation does not establish what the GRU encoded. A separate bound enumerates all 37 subsets of zero, one or two trials for each stream. Even granting access to the realized outcomes, selecting one subset shared across goals can add only 6.82 points [5.91, 7.81] over the GRU in the primary yaw condition.

[Recurrent controls for every tolerance](gru.md) include a tighter check for the most ambiguous case. At 50 mm and 5° with the coarse sensor, a separate best subset per hidden profile could lead the GRU by 10.29 points. Some profiles produce identical input streams. Requiring them to share the choice reduces that empirical maximum to **9.32 [8.62, 10.03]**. The interval includes ten. The feasible reference led by 0.84 points [−0.13, 1.77]. The bounds concern the specified observation, frozen action decoder and raw-record format. They cannot rule out other action menus, models, or different future setups.

## Checks and scope

The 96 training and 48 development fixtures are disjoint. Paired intervals use 20,000 whole-fixture resamples at seed 191223. Siblings, goals and the three fixed model seeds stay together. The sweep uses the same setups throughout. The [control audit](control_check.md) independently checked all 868,320 primary and sensitivity action decisions in the initial screen. The [follow-up](gru.md) checked all 24 recurrent fits. This is development evidence conditional on these fits. Confirmation data remain untouched.

The merged banks include 62,208 distinct executed actions. All 5,218 training and 2,289 development workspace violations count as failures. We checked all restored observations and replayed 432 stratified matched launches exactly. The fingers contacted the cube on every sampled replay. The maximum pre-contact horizontal settling motion in this sample was 0.1063 mm. Body-center limits allow partial overhang. The history mechanism has access to end-of-trial responses only. Generalizing to a moving camera, no resets or a continuous feedback controller would require further evidence.

[Task](protocol.md) · [Controls](controls.md) · [Tolerances](precision.md) · [Mass adjustment](insert.md) · [Reproduction](reproduction.md) · [Physical study overview](../roadmap_20261212/physical-qualification-20261214.md)
