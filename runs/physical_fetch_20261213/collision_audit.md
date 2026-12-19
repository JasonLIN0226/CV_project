# Physical checks on two-puck FetchSlide

**All 8,347 successful development goal labels involved puck-to-puck contact.** The gripper never touched the far puck, and neither puck crossed the joint-shot position limits. Two details affect interpretation. The matched starting states retain small motions. Separately, several individual calibration slides carried a puck center past the table edge. No records were removed.

[Task](collision.md) · [Audit plan](collision_audit_plan.md) · [Training checks](collision_audit_train.json) · [Development checks](collision_audit_dev.json) · [Calibration exits](collision_audit_exposure.json)

| Physical observation | Train | Development |
|---|---:|---:|
| Joint launches, excluding repeats | 13,824 | 6,912 |
| Robot touched near puck | 13,824 | 6,912 |
| Near and far pucks touched | 11,664 | 5,891 |
| Robot touched far puck | 0 | 0 |
| Joint center exits or falls | 0 | 0 |
| Verified goal labels | 69,120 | 34,560 |
| Successful goal labels | 15,850 | 8,347 |
| Successful without puck contact | 0 | 0 |
| Fresh joint replays matched exactly | 864/864 | 432/432 |
| Individual probe replays matched exactly | 192/192 | 96/96 |
| Replayed collisions with positive normal impulse | 750/750 | 364/364 |

Both contact flags and actual impulses matter. In every sampled impact, the robot touched the near puck first. The median normal impulse between pucks was 0.640 N·s on development. We counted a center outside the table footprint or below 390 mm as a violation. Checking every 2 ms in the replay subset agreed with the 40 ms sampling in the full bank.

## What was measured?

The [audit](../../scripts/aggregate_results/physical_fetch_collision_audit.py) independently recompiled the native FetchSlide-v4 XML using a separate parser, added the second cylinder and free joint, and verified native robot geometry, joint types, mass, cylinder inertia and actual table contact friction. All 144 joint fixtures and 288 single-puck calibration fixtures reproduced the stored integration states and last four observations exactly. The script reran one speed per joint sibling, distinct from the generator's duplicate. It separately checked one calibration speed and profile per object per reset. Every stored trajectory had finite values, consistent drive commands and unit quaternions. Joint-shot effort, terminal distances and success labels matched recomputation.

The original environment exposes a gripper and one puck. The second center is a task-specific position measurement derived from the simulated body. The native sites, body centers and position coordinates of both free joints agree. Blocked-gripper callbacks refresh kinematics after stepping. The classifier receives quantized travel at known speed IDs and object IDs. The [input test](../../tests/pusht/test_physical_fetch_collision_audit.py) checked which object and which profile supplied each record under both 8- and 16-probe schedules. This remains a modified simulation with direct physical measurements.

## Matched zero commands leave residual motion

All profiles begin from the same fixture after six neutral commands at nominal mass and friction. The hidden settings are switched at release. This isolates the intervention but differs from letting each object settle under its own mass and friction. On development, the near puck began 93.15–97.06 mm ahead of the gripper and both centers were 199.16–200.52 mm apart. The near and far pucks retained median linear speeds of 1.98 and 2.94 mm/s and angular speeds of 1.91 and 1.15 rad/s. MuJoCo contacts were compliant, with signed overlap as large as 6.71 mm among initial table contacts.

To measure the consequence we reran every matched profile for all 26 ticks with zero commands. The far puck moved forward at most 3.91 mm in [training](collision_audit_idle_train.json) and 5.67 mm in [development](collision_audit_idle_dev.json). Its maximum 3D drift was 8.79 mm. **No idle run reached any goal** across the 1,296 initial states. Even the closest request needs more than 10 mm of forward travel. These checks exclude idle motion alone as an explanation for success on these cases. They do not quantify its effect on the impact trajectory.

The table reports first-to-last movement over four zero-command measurements in each development bank. It includes [earlier single-puck studies](collision_audit_single.json) for the same settling check. Transfer groups share starts.

| Puck | Median 3D movement, mm | Maximum 3D, mm | Median planar, mm | Maximum planar, mm |
|---|---:|---:|---:|---:|
| Uniform friction | 0.456 | 0.474 | 0.075 | 0.096 |
| Heterogeneous table | 0.460 | 0.476 | 0.086 | 0.088 |
| Insert and friction | 0.834 | 0.844 | 0.068 | 0.069 |
| Each transfer group | 0.836 | 0.845 | 0.068 | 0.069 |
| Joint launch, near | 0.462 | 0.476 | 0.079 | 0.088 |
| Joint launch, far | 0.572 | 0.971 | 0.223 | 0.832 |

## Calibration caveat

At sampled ticks during calibration the active puck remained at least 242.7 mm from the parked puck's center. The center-to-center collision diameter is 50 mm. At speed ID 14, amplitude 0.95, **9/4,608 training and 5/2,304 development probe shots** crossed the table boundary by up to 26.79 mm. No height violation was recorded. This affects 9/864 training and 6/432 development streams for eight probes, or 27/864 and 15/432 for the full sixteen. The original scoring concerns the later joint launch. A claim of entirely on-table exploration would be unsupported.

## Reproduce

The independent simulator used Gymnasium 1.4.0, Gymnasium Robotics 1.4.2, MuJoCo 3.3.7 and NumPy 1.26.4. Run from the project root with the original input banks. Existing audit receipts are checked on rerun.

```bash
set -eu
export PY=/private/tmp/cvwm-fetch-env/bin/python
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for mode in idle single train dev
do
    "$PY" -B scripts/aggregate_results/physical_fetch_collision_audit.py "$mode"
done
"$PY" -B tests/pusht/test_physical_fetch_collision_audit.py
"$PY" -B tests/pusht/test_physical_fetch_collision_audit.py --exposure
```
