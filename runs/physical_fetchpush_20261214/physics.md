# FetchPush physical integrity and state value

## Audit plan

Use the existing [protocol](protocol.md) and all original train and development resets. Compare file hashes and seeds. Independently reconstruct the pre-intervention conditions and verify all 25 stationary values, the complete saved integration state and every crossed friction and mass intervention. Check the cube's side length, density-consistent inertia, matrix geometry, motion command cap, displacement, yaw, tilt, action effort, exit flags and every pose, rotation and translation score. Preserve all failures. The cube's commanded yaw is an orientation of the simulated body frame.

Run one fresh physical replay on each of 144 setups, distinct from the generator's own repeated action on that sibling. Cover each of 16 commands six times on training and three times on development. Use all nine friction and mass combinations once for each command across the two samples. Assign these combinations to resets by minimum random cost, excluding the original repeated launch, with seeds 26153 and 26154. Check trajectories exactly at each observation and inspect contact at every 2 ms integration step. Count only positive normal forces for actual contact. Record links, effective sliding coefficients, unintended contacts, substep exits and any motion before the first active push. The archive stores only the 22 observed poses per launch. Full substep and contact evidence is therefore limited to these replays.

For each fixed goal and observed fixture, enumerate the 16 commands over all nine siblings. Compute statewise best, best common, difference and whether a common optimal action exists, retaining ties. Repeat separately for each fixed mass over friction and each fixed friction over mass. Use all five goals with equal weights. Bootstrap 20,000 whole-fixture draws with seed 191223 within split. Compare the predeclared primary pose criterion with the 15-point F1 target. Report translation and rotation separately. State value is a prerequisite for testing the value of observable history. This audit does not train a selector or inspect confirmation cases.

## Results

**The simulator checks passed. All three endpoints fell short of the 15-point state-value criterion.** For the primary pose request, knowing both the mass and friction increased success by 11.44 percentage points. The upper end of its paired 95% interval was 13.52 points. Changes to friction mattered more than changes to mass in this action menu.

| Development request | Best action per state | Best common action | State gain, pp [95%] | No shared optimum | Mass gain, pp | Friction gain, pp |
|---|---:|---:|---:|---:|---:|---:|
| Pose | 90.19% | 78.75% | 11.44 [9.40, 13.52] | 52.08% | 2.13 | 8.33 |
| Rotation | 90.88% | 81.11% | 9.77 [7.96, 11.67] | 47.92% | 2.22 | 6.20 |
| Translation | 93.80% | 87.31% | 6.48 [5.00, 7.96] | 20.00% | 0.00 | 6.48 |

The best common action is chosen retrospectively for each reset and goal across all nine siblings. It gives the common-action benchmark for this finite intervention distribution. A fitted controller may achieve a lower value. Single-factor gains hold the other factor fixed, so their values need not add to the joint gain. The training estimates of joint gain were 11.37, 9.93 and 7.66 points respectively. All 33 corresponding development state-value statistics and their grouped intervals agree with the [separate score file](scores.json) to within 10⁻¹⁴.

**Ties matter.** At least two commands tied for best common pose performance on 42.92% of development reset-goal pairs. For translation that fraction reached 92.08%. A change in a launch's outcome is weaker evidence than a change requiring different decisions. Varying mass alone altered some trajectories but never removed every common optimal translation action in development.

### Physical checks

- Reconstructed the 96 training and 48 development starts, four stationary frames and complete integration states. All 1,296 sibling restores matched all 25 actual observation coordinates. The 50 mm cube used uniform-solid inertia proportional to mass. Measured sliding friction matched the table value at cube–table contact and 1.0 at cube–finger contact.
- Checked all 20,736 archived launches, 456,192 poses and 311,040 binary outcome labels. The total forward command magnitude was 4. All pose, yaw, translation, effort and violation tests agreed. There were 1,813 training and 798 development violations. They stayed in the denominator as failures.
- All 144 extra launches reproduced every archived position and orientation matrix exactly. Both fingers applied positive normal force to the cube on every sampled launch. The fingers also contacted the table. First positive cube–finger force occurred between 68 and 288 ms. Maximum horizontal drift before contact was below 3 × 10⁻¹¹ m. The largest early 3D drift was under 0.20 mm.
- The 63,360 monitored substeps yielded 23 sampled exits and no disagreement with the 22-tick violation flags. The cube also contacted the robot base on 23 sampled launches and world geometry on 18. Every such launch was already a violation. No sampled nonviolating launch involved those contacts.
- Only the sample has direct force and substep evidence. The remaining launches use archived tick observations and the generator's own repeat checks. Workspace limits refer to the center of the cube, allowing partial overhang. Body-frame yaw on a symmetric cube is a simulator pose measurement. This is a modified FetchPush-v4 diagnostic, with no claim about visual observability, standard benchmark performance or learned retention.

[Independent audit code](../../scripts/aggregate_results/physical_fetchpush_physics.py) · [Per-reset effects, contact summaries and replay IDs](physics.json) · [Training receipt](train.json) · [Development receipt](dev.json)
