# FetchPush two-stage replay audit

All 96 saved fixture–face snapshots and their four recent observations reproduced exactly. Each of 1,728 friction and insert interventions restored the same recent observation for its fixture and face. The check reconstructs each inertia tensor independently from the two mass components and verifies its pose in the scene.

One load and prefix per fixture and face were checked in MuJoCo. Restoring at tick six and replaying **384 continuations** reproduced the saved gripper positions, cube positions and orientation matrices exactly. The audit also reran 96 calibration strokes. At least one sampled tick showed finger contact in 96 of the 96 replayed prefixes by the branch. These checks sample replays. The six-tick prefixes agree across all four suffixes in all 6,912 recorded prefix groups.

The independent reconstruction checked 552,960 binary goal labels and 6,912 probe bytes against the scoring implementation. At 20 ticks, the position metric is 3D with a −90 mm x target relative to the settled cube. The yaw change is measured from the initial face and wrapped at 180°. Center-based workspace tests recorded 2 delivery and 0 calibration violations. A center test permits partial overhang. The 10° upright check failed on 2 deliveries.

## Value of information

Success in percent. Increments in percentage points. Each family combines two faces, all 18 hidden settings and five goals. The paired 95% intervals use 20,000 whole-fixture resamples, seed 191223.

| Position / yaw | Best common | State before | Gain [95%] | State at tick 6 | Before minus tick 6 [95%] | No shared optimum |
|---|---:|---:|---:|---:|---:|---:|
| 30mm / 10deg | 47.27 | 73.09 | 25.82 [24.84, 26.81] | 57.81 | 15.28 [14.40, 16.17] | 478 / 480 |
| 30mm / 5deg | 31.42 | 56.55 | 25.13 [24.38, 25.88] | 42.06 | 14.49 [13.65, 15.34] | 480 / 480 |
| 20mm / 10deg | 29.48 | 49.54 | 20.06 [18.91, 21.18] | 37.70 | 11.84 [10.84, 12.79] | 455 / 480 |
| 20mm / 5deg | 19.57 | 35.83 | 16.26 [15.44, 17.04] | 26.22 | 9.62 [8.91, 10.31] | 383 / 480 |

The best common action maximizes the number of successes over hidden settings per fixture, face and goal. For the tick-six bound, first maximize over four continuations separately per hidden setting and prefix, average over settings, then pick a single prefix. This grants perfect information after the first commitment, upper-bounding reactive performance **under this menu and branch time**. A small gap between these two privileged policies does not establish that real feedback recovers the difference.

## Which information matters before contact?

The following diagnostic reveals only the specified factors at the start. It recomputes the best common action within each set of still-possible worlds. Lateral and longitudinal refer to the initial push direction along the negative x axis, so the two body axes swap roles when the fixture rotates 90°. These are separate interventions. Their gains need not add.

| Privileged information | Gain over best common, points [95%] |
|---|---:|
| Lateral | 17.60 [16.23, 19.00] |
| Longitudinal | 2.43 [2.05, 2.82] |
| Friction | 3.95 [3.21, 4.70] |
| Both insert coordinates | 19.86 [18.46, 21.28] |
| Lateral and friction | 23.91 [23.01, 24.81] |
| Longitudinal and friction | 7.07 [6.37, 7.81] |

For the primary task, giving the planner a fixture-specific table of outcomes indexed by identical eight-byte calibration histories yields 73.09% success. Using only the four probes from the requested face in this calculation loses 0.69 points. These are finite-sample ceilings granting the fixture distribution and outcomes for fitting the lookup. They are optimistic when byte histories are nearly unique. Neither is a deployable policy or a test of visual sensing.

The simulator replays reuse the setup and mass intervention functions. Pose, branch, trajectory, command, label and conditional grouping checks are implemented separately. Measurements assume body-frame pose access on a symmetric object. Each probe is reset to the same fixture, and only the delivery is continuous across its two stages. This audit covers development data only.

[Script](../../scripts/aggregate_results/fetch_turn_audit.py) · [Machine-readable checks](audit.json) · [Protocol](protocol.md)
