# Can a Panda deliver a loaded plate without losing its cargo?

This modified [LIBERO-Goal fixture](../physical_libero_20261213/README.md) tests the [E1–E4 and F1 requirements](../../docs/context-retention-for-pretrained-world-models.md#8-experiment-e--physical-intelligence-benchmark). The unladen plate and heavier plate had weak complementarity. Here a single push must transport a second object whose slip depends on an independently varied contact surface. Design trials on fixture 0 preceded this protocol. No scored placements have been executed. Use development only. Do not fit a selector.

## Physical episode

Use the existing robosuite Panda controller, plate and cream-cheese package meshes in MuJoCo. The scene stays at the canonical fixture, with plate and package masses and inertias multiplied by ten. Center the plate at (75,90) mm with independent offsets uniform on [−4,+4] mm in each coordinate. Offset the package by another independent draw on each coordinate. Use setup seeds 15101–15112 for the action estimator and 15113–15128 for the development screen. Approach with closed gripper behind the plate, settle the load, and capture the full integration state, gripper drive and four recent samples from this common positioning sequence. The deployment sensor is an idealized top-down tracker of plate and package centers rounded to mm and the public clock and commanded profile. This is a state-derived tracking proxy. No images, velocities, contact flags, friction, hidden labels or outcomes enter the planner.

The two independent unmarked coefficients are plate sliding friction 0.24 or 1.05 and package sliding friction 0.08 or 1.10. Plate collisions take priority over the table and package collisions over the plate. Set these properties after positioning. Restore identical positions, controllers, recent measurements and last commands between all trials. The material interventions affect both the probes and final pushes from that setup. The probes are separate calibration runs with deliberate repositioning. A common recent sequence from positioning also follows the calibration history in the observation stream. The setup is repeatable by construction. This is a modified goal and fixture, with no official suite score.

Three 11-command probe strokes use the first, third and fourth profiles below, each followed by nine commands to lift away. The robot observes both object centers at every command. Their execution order can be shuffled because each uses the same restored initial state. Each of the 16 deployment motions is one continuous push followed by nine withdrawal commands. Vary z, horizontal speed cap and number of push commands as follows.

| Height, mm | Speed cap | Duration, commands |
|---|---:|---|
| 900 | 0.84 | 15, 18, 21, 24 |
| 904 | 0.83 | 12, 15, 18, 21 |
| 908 | 0.84 | 10, 13, 16, 19 |
| 912 | 0.83 | 9, 12, 15, 18 |

The primary goal is revealed after the probes. It requests package y at 180, 210 or 240 mm with equal probability. Require a final package position within 8 mm along y and 30 mm of x=75 mm, the package remains supported by the plate at the end, their projected centers are within 18 mm at the end, and neither leaves the table bounds or separates horizontally by more than 45 mm at any sampled control step. Also report a plate-only control at the same x,y tolerances, ignoring the package. Score terminal pose, distance, effort, support and violations. Score every candidate from the same complete fixture state for each of four equally likely material combinations. Repeat action 0 in each condition and verify exact equality. Count the observed physical state value, the best common action for each placement and goal with ties, the value of either single property and the fraction without any successful action.

## Stopping rule

Estimate success from all calibration positions, or recent alone, using squared distance between measured positions at corresponding commands and five nearest training examples including all ties at fifth place. Give the smallest action index priority on ties. These are fitted policy comparisons, distinct from the exact finite action table. Report paired intervals after resampling independent placements 20,000 times with seed 65433. Group properties, goals and methods within each placement.

Proceed to E3 only when full-history success improves by at least 15 percentage points over recent and state has practical value. Test strong shortcuts before any learned selector. A frame is four int16 coordinates and one byte of command time, for 18 bytes across two slots beyond the shared recent window. A fixed-time, contact, FIFO, coverage, uniform and adaptive reference, early goal reference, exact streaming summaries under this budget, reactive controllers, compact recurrent state and privileged bounds are the required controls before qualification. If a candidate fails an earlier gate, a decisive bound suffices to stop. A causal reference must recover 70% of the observed gain and lead all simple and compact competitors by 10 percentage points. All analyses are exploratory. No F2, F3, confirmation or pretraining claim.
