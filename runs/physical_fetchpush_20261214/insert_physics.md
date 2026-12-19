# FetchPush insert audit

## Plan

Use the [insert intervention](insert.md), original [pose archive](protocol.md), original [physics audit](physics.md) and all four [placement tolerances](precision.md). Check hashes and independently rebuild all setup states, stationary observations, total masses, frictions and probe orders. Within a setup index the original material combination by 3 × friction index + mass index. Inside that combination, concatenate the uniform cube, negative local-y slab and positive local-y slab in that order. Verify all 27 starts per setup and check the two-component center and inertia by adding their separate moments about the composite center. Recompute command effort, poses, bounds, and all four goal tests. Use all cases.

For each setup replay a matched triple. Use the same material and command for all arrangements, avoiding the generator's own repeated command for all three. Allocate three repeats per command across the 48 development setups and six across the 96 training setups with random-cost matching at seeds 29091 and 29092 respectively. Across both splits the triples exhaust all nine material indices and 16 commands once per arrangement. Compare every sampled trajectory, monitor positive normal forces and check workspace limits at each 2 ms substep. The other launches retain only the archived observations.

Compute statewise versus best-common action gains for each goal and setup across all 27 hidden alternatives. Condition on the other two properties when assessing just friction, mass or mass distribution. Preserve optimal ties and keep the five goals, all commands and all 27 siblings within each setup. Report 20,000 whole-setup percentile resamples at seed 191223 separately by split. The 50 mm and 10° pose criterion remains primary. State value at or above 15 points permits history testing under the protocol. It cannot, on its own, qualify a task for selector fitting.

### Post hoc decomposition

After the development state results were available, additionally reverse the conditioning. Reveal only one property, average over the nine combinations of the two unknown properties and select the best common command for each revealed value. This is a privileged finite-sample diagnostic. It measures how much of the state value could be related to a single property. It grants the true property and direct access to the outcome table when optimizing each conditional decision. No deployed controller is credited with these scores.

## Results

**State value clears 15 points at all four tolerances.** At the primary criterion, the best launch knowing all three properties succeeded 70.51% of the time, compared with 37.21% for one shared command across the 27 alternatives. The difference is 33.30 percentage points [32.24, 34.35], an increase of 21.87 points [20.37, 23.36] over the [uniform-cube comparison](physics.md). The next question is how much of that value is available through the actual observations and memory limit.

| Development tolerance | Joint gain, pp [95%] | Friction gain, pp | Mass gain, pp | Arrangement gain, pp |
|---|---:|---:|---:|---:|
| 50 mm, 10° | 33.30 [32.24, 34.35] | 5.56 | 1.44 | 30.31 |
| 50 mm, 5° | 26.37 [25.00, 27.70] | 8.04 | 4.46 | 17.25 |
| 25 mm, 10° | 30.26 [29.14, 31.40] | 6.79 | 1.91 | 26.02 |
| 25 mm, 5° | 22.45 [21.20, 23.67] | 7.25 | 3.60 | 13.13 |

The single-property columns vary one property while holding the other two fixed. They are not additive. No single command was optimal for all 27 alternatives in 239 of the 240 primary setup-goal pairs. In 100 of those 240 comparisons multiple actions tied for the highest common score.

### What if only the arrangement were known?

For the primary tolerance, the best action knowing just the arrangement succeeded on 62.87% of these decisions. It gained 25.66 points [24.80, 26.51] over knowing none of the three properties. Revealing the actual mass and friction too could add 7.64 points [6.47, 8.86]. Under the tighter 50 mm and 5° tolerance the corresponding residual was 11.70 points [10.59, 12.78]. The extra state value at the original tolerance depends heavily on distinguishing three mass arrangements. This supports checking a simple compact estimator. It does not imply that the arrangement can be identified reliably from the allowed observations.

### Verification

- Rebuilt all 144 setups and verified all 3,888 restored states. The 25 stationary observation coordinates and full integration state matched exactly for all three arrangements. The combined center displacement agreed with 0 or ±14 mm in local y to within 1.4 × 10⁻¹⁷ m. Principal inertias agreed with separately calculated component moments to within 2.2 × 10⁻¹⁹ kg m².
- The array order was friction, then mass, then arrangement. The uniform cube comes first, then the negative-y and positive-y inserts. Checked the ordering against the downstream input on both splits. All 40 overlapping development statistics in the [separate state-value receipt](insert_physics_scores.json) and the corresponding training calculations agreed within 10⁻¹⁴.
- Verified all 62,208 archived actions and 1,244,160 pose labels across the four tolerances and five goals. Retained the 5,218 training and 2,289 development exits as failures. Training joint gains were 33.13, 26.23, 30.34 and 22.06 points in table order.
- All 432 matched replay trajectories agreed exactly at the 22 recorded ticks. Both fingers exerted positive normal force on the cube on every replay. Effective friction matched the intended table and finger values. All 58 sampled exits agreed with the finer workspace test over 190,080 substeps. Contacts with the robot base or world geometry occurred only on failed exits. The archive does not provide direct substep evidence for the remaining trajectories.
- Maximum horizontal motion before first hand contact was 0.1063 mm or less in the sample. Intervening on the inertia perturbs subsequent settling, although the initial observations match. The specified observation codes use the terminal result. These claims are for a simulated cube with body-frame pose sensing and a fixed launch menu. No visual identifiability or official FetchPush score is implied.

[Audit script](../../scripts/aggregate_results/physical_fetchpush_insert_physics.py) · [Replay logs, source hashes and paired statistics](insert_physics.json) · [Training receipt](insert_train.json) · [Development receipt](insert_dev.json)
