# Can a robot remember which contact changed its next action?

The subsequent gripper pilot closed this line of experiments. A fixed feedback controller matched full-history goal attainment on the development trials. [Gripper results](../door_gripper_20261210/README.md)

We propose a closed-loop manipulation task in which a Panda arm learns how a door responds by interacting with it. The hinge has two hidden properties. Breakaway friction determines whether a small pull starts motion. Damping determines how much resistance the arm encounters at speed. The same stationary image can be consistent with different responses to the next pull. The stock robosuite Door environment exposes both physical parameters and fixes their values. This experiment would vary them while keeping the geometry, appearance and latch fixed. [Door environment and defaults](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.2/robosuite/environments/manipulation/door.py#L264-L270)

The larger task is **repeated cabinet manipulation in a changing kitchen**. Start with RoboCasa’s `RestockBowls`, which requires opening a cabinet, carrying bowls into it, and closing it. The first pull can inform the later closing action after intervening contacts with the bowls. Across tasks, give different cabinets persistent mechanics and change their distribution over deployment. The robot chooses which contacts to keep as evidence about each fixture. A useful memory should reduce failed grasps, repeat probes or task time on a later visit. Persistent fixture mechanics and the deployment learning protocol would be our additions. [RoboCasa composite tasks](https://robocasa.ai/docs/build/html/tasks/composite_tasks.html)

In Motion the physical trajectory is prerecorded and target positions are available even behind the occluder. Our PushT data collector scripts subsequent actions. Here a different memory can lead to a different physical intervention, and the update sees only what the robot can measure afterward. [Motion experiment](../motion_v2_per_step_20261210/README.md) · [PushT action generation](../../src/bounded_memory/environments/pusht/pusht_cog_natural.py#L132)

## Development pilot

The identical 0.75 N·m pulse moved the simulated hinge by 0.052–0.124 radians across its four settings. A single constant pulse produced 0.0413 rad terminal RMSE. Choosing the pulse separately for each setting reduced that to 0.0244 rad. A single feedback controller already did better than both open-loop controls. [Physics and controller outputs](physics.json)

| Feedback given to the angle controller | Target reached within 0.02 rad | Terminal RMSE |
|---|---:|---:|
| Latest two angles, common gains | 8/16 | 0.0166 rad |
| Latest two angles and one remembered visual probe | 14/16 | 0.0091 rad |
| Latest two angles and true hinge setting | 16/16 | 0.0038 rad |

The denominator is four held-out placements crossed with the same four physical settings. In every placement, the four starting RGB images were pixel-identical. The same probe produced different frames. Using one number from that observation corrected six of the eight misses and preserved all eight previous successes. This simple readout is a baseline for the harder task. These are development diagnostics on a fixture with direct actuation. Robot-gripper success and learning after a physics shift require the closed-loop experiment below. [Camera interventions](camera.json) · [Paired controller readout](probe_memory.json)

The [probe](../../scripts/evaluate/door_memory_feasibility.py) compares four combinations of friction and damping in paired Panda scenes. It applies seven calibrated torques directly to the hinge for 0.30 seconds from the same physical configuration. It asks whether the same camera view can precede different responses and whether knowing the regime changes the open-loop pulse that best produces a 0.15-radian displacement. MuJoCo hinge angle supplies an evaluator readout. Each regime's best pulse is a privileged, in-sample diagnostic. The full task uses the robot gripper and feedback control.

We also test how much of this difficulty a simple feedback law can remove. Every 50 ms it reads the two most recent hinge angles, estimates angular velocity, and updates torque under a 2 N·m peak cap. Tune proportional and derivative gains on the first four placements and score the last four against a 0.02-radian terminal tolerance. Compare a single gain setting against settings tuned separately for each hidden regime. This diagnostic gives the controller an exact angle sensor and direct hinge actuation.

An intermediate control uses one scalar memory, the mean absolute RGB change between the initial image and the end of the 0.75 N·m probe. For each evaluation scene, retrieve the nearest such change from each development placement, average the four corresponding vectors of control losses, and select the gains with the smallest average. This readout receives no regime label. Development control losses and live angle feedback use the same instrumented hinge readout in all arms. Probe and control are separate interventions from the same initial configuration. [Readout and split](../../scripts/aggregate_results/door_probe_memory.py)

## First closed-loop experiment

**Task.** Give the arm a target opening angle with a tolerance, a time limit and a fixed effort allowance. It can touch, pull, pause and regrasp. Sample hinge properties and door placement independently of appearance. The distribution of hinge properties changes between blocks of episodes without announcing the switch. Individual doors still vary within each block. Set the goal distribution, limits and shift schedule on development scenes before looking at transfer runs.

**Information.** Give every policy the same RGB, arm/gripper proprioception, issued controls and goal. The selector chooses which four older observation–action chunks survive beyond the common recent window. Fix chunk size, stride, bytes and read frequency across retention arms. The small reader adapter conditions a shared pretrained backbone on that memory. A common planner uses its action-conditioned forecasts to pick and execute the next gripper command. Simulator hinge state, physics labels and annotated contact times are reserved for evaluator diagnostics.

To test active probing, let the planner compare moving immediately with spending one action on a probe and then choosing a pull conditional on its observed response. Charge both paths for every action. Count repeat probes and draw the same number of candidate plans per arm. This comparison measures whether memory can save a physical interaction.

**Two clocks.** Within a trial, the memory and actions change while network weights remain fixed. After the trial, score the forecasts already issued, then update on the newly observed targets. The base predictor stays frozen. A persistent adapter can learn how to use informative contacts across trials. Freezing weights within a trial prevents them from becoming an uncounted store of that trial's contacts. A separate byte-capped training buffer holds retained contexts, executed actions and observed targets. The planner cannot query this buffer. Reset weights and training replay at the start of each independent deployment sequence.

| Online updates after each trial | Reader adapter frozen | Reader adapter updated |
|---|---|---|
| Selector frozen | Frozen reference | Reader adaptation alone |
| Selector updated | Memory learning alone | Joint adaptation |

All four start from the same model and selector, receive the same episode count, physical action budget, planner search and model-call allowance, and act in separate simulator instances with paired initial conditions. Use the same replay limit and update schedule per active module. Include a jointly trained offline reference that spends the same number of updates on the original corpus. Use recent-only feedback, full observable history and a compact recurrent controller as controls. Online system identification from state–action history is especially relevant because two hinge parameters may fit in a very small latent state. A regime oracle measures the physical headroom. [Online System Identification](https://arxiv.org/abs/1702.02453) · [VariBAD](https://arxiv.org/abs/1910.08348) · [DreamerV3](https://www.nature.com/articles/s41586-025-08744-2)

**Supervision.** At time $t$, predict the next observable features and proprioception for the issued action $a_t$. Store the forecast before $o_{t+1}$ arrives. Its error trains the adapter without cue or mechanics labels. Different memories may also be scored for predicting that same executed action. When alternate memories would lead the planner to take different actions, use separately executed simulator branches or sampled returns from the acting selector to assign control credit. Reusing one recorded future for every proposed physical action gives the wrong target. [Theory on memory-induced histories and feedback](../../output/pdf/budgeted-memory-world-models-theory-expanded-with-section-23.pdf)

In trial $k$, $R_t$ is the recent window, $M_t$ the retained chunks, $g$ the requested opening and $\phi_0$ a frozen observation encoder. The following quantities are logged before the learner's next update:

$$
M_t\sim\pi_{\theta_k}(\cdot\mid R_t,M_{t-1}),\quad
a_t=\mathrm{Planner}(F_{\psi_k},R_t,M_t,g),\quad
\widehat z_{t+1}=F_{\psi_k}(R_t,M_t,a_t),\quad
\ell_{t+1}=\|\widehat z_{t+1}-\phi_0(o_{t+1})\|^2.
$$

The physical trajectory now depends on the retained memory through $a_t$. A robot that avoids contact can make its own future easier to predict. Task success and effort therefore determine whether adaptation helped control. Forecast error explains what changed in the reader.

**Decision rule.** First test whether full observable history improves goal attainment over a tuned recent-only feedback controller, including a high-gain pull, under the same effort limit. Then test whether a compact system-identification state captures the gain. If recent-only already succeeds as often and as efficiently, the door has failed as a memory benchmark. If a compact state closes the gap, it becomes the baseline a learned selector must match or beat. For the four learning arms, measure success within budget throughout a shift, paired by independent deployment sequence. Report first-episode performance and recovery over a fixed window, alongside applied effort and predictive error measured before updates. Quantify joint learning using the interaction $(S_{11}-S_{10})-(S_{01}-S_{00})$, where $S$ is mean post-shift success and the subscripts indicate selector and adapter updates.
