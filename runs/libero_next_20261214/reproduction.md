# Reproducing the two-object LIBERO screen

[Protocol](protocol.md) · [Low-traction variation](slide_protocol.md) · [Feedback check](feedback.md) · [Results](README.md) · [File hashes](SHA256SUMS)

## Inputs

The study uses the existing [LIBERO setup and dependency versions](../physical_libero_20261213/reproduction.md). The [original simulator session](../../scripts/evaluate/physical_libero.py) verifies the BDDL and the upstream fixture. We changed the task, object placement, density, friction priorities, action menu, stopping rule and observation channel for this study. Each new [placement record](families/) retains the original session metadata for provenance. Its nested original fields for task, candidate parameters, calibration, protocol and source describe that base session. Use the new record's top-level protocol and source and its metadata entries for candidates, probes, masses, inertia and materials for this study.

The MuJoCo integration state includes controls and warm-start values. We also save the gripper drive and static body transforms. Before a branch we restore the snapshot and canonicalize the deterministic fixed-impedance controller, action goal, observation caches and timing. A new episode obtains the same four recent position-and-command samples under each material pair. Those samples are collected at the end of common positioning, before changing the coefficients. Calibration runs then restart from that position. For the decision we restore it again, using the four common samples as recent observations. These samples do not demonstrate that four commands of natural settling would erase evidence of the material. Servo feedback comes from the gripper even when the action estimator has no history.

The [collector](../../scripts/evaluate/libero_next_collect.py) and [lower-traction replay](../../scripts/evaluate/libero_next_slide.py) save executed commands, tracked coordinates and outcome labels in the JSON records. Forces, positions and orientations evolve in MuJoCo at 500 Hz. Commands and checks of cargo separation, workspace limits and finger contact are sampled at 20 Hz. These checks can miss events between control samples. A contact count of zero is inconclusive. The control signal combines a saturated position error divided by 34 mm and a closed-gripper command. The cap applies to each translation coordinate. Effort is the sum of squared translational command components. Success uses the final sampled positions 450 ms after switching to the withdrawal motion. The plate-only score uses the same actual branches with the package still present.

## Running in a clean project copy

Keep the old experiment files intact. Start in a fresh copy with the parent LIBERO driver and scorers, all new scripts and tests, and only the three initial design notes in the new output directory. Set the original simulator paths and an existing LIBERO config as in the earlier run.

```bash
set -eu
export LIB="$HOME/Desktop/agentic_wm/.runtime/LIBERO"
export PY="$HOME/Desktop/agentic_wm/.venv/bin/python"
export DIR="$PWD/build/libero_next_20261214"
export PYTHONPATH="$PWD:$LIB" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$DIR/mpl" NUMBA_CACHE_DIR="$DIR/numba" XDG_CACHE_HOME="$DIR"
export LIBERO_CONFIG_PATH="$PWD/build/libero_physical/config"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$DIR" runs/libero_next_20261214/{families,slide}
"$PY" -B scripts/evaluate/libero_next_collect.py --part 0 &
first=$!
"$PY" -B scripts/evaluate/libero_next_collect.py --part 1 &
second=$!
wait "$first"
wait "$second"
"$PY" -B scripts/evaluate/libero_next_score.py
"$PY" -B scripts/evaluate/libero_next_slide.py --part 0 &
first=$!
"$PY" -B scripts/evaluate/libero_next_slide.py --part 1 &
second=$!
wait "$first"
wait "$second"
"$PY" -B scripts/evaluate/libero_next_score.py --slide
"$PY" -B scripts/evaluate/libero_next_replay.py
"$PY" -B scripts/evaluate/libero_next_check.py
"$PY" -B tests/pusht/test_libero_next.py -v
```

The saved state files live in the local build directory. They can be regenerated with the collectors. Timing and compression metadata affect file hashes. Compare commands, positions, final labels, and decisions rather than matching elapsed time. The collectors skip existing placement records and scoring refuses to overwrite results.

## Memory and decision costs

At a probe tick the model sees four integer millimeter coordinates, two per tracked object. It also knows the commanded stroke from the clock. All controllers know the menu and receive the same four recent observations at the start of deployment. The final destination is hidden throughout history collection except in explicitly advance-goal references. The nearest-neighbor estimator has a common static training bank of 48 trials per comparison, one for each material setting in each of the 12 training placements. Each full template contains 60 historical and four recent samples plus 48 binary success labels. The planner uses squared distances at matching sample times, includes all ties at the fifth neighbor, and chooses the lowest action ID on a success-vote tie.

| Rule | Additional persistent bytes | Work per decision |
|---|---:|---|
| Recent | 0 | One vote over 48 templates |
| Full history | 480 | One vote using 60 extra measurements |
| Per-stroke displacement | 12 | Store two first y coordinates per probe and replace them with endpoint differences, then one vote |
| Streaming projection | 16 | Four float32 accumulators updated per tick with a training-only linear map, then one vote |
| Reactive duration | 1 | Keep the profile, then use the most recent four samples at command nine for the second vote |
| Two records | 18 | Two four-coordinate int16 records with one byte of time each, one final vote |
| Greedy two-record reference | 18 | Four votes per overflow across 58 overflows, then one final vote |

Clocks, current inputs, the recent window and all static weights are shared allowances. The four-component transform has a training mean of 240 float32 coordinates and a 4×240 float32 basis. Its centered projection can be accumulated on arrival without retaining a history. Summing exact distances to all 48 full templates online would instead require 384 bytes with int64 totals. The feedback rule receives only the last four samples of the nine-command physical prefix and its profile. Each available duration is at least nine commands long. Prefix commands and observations must match exactly across durations under the same profile.

## Additional menu and diagnostics

A full fresh reproduction of the subsequent checks also needs the [menu revision](short_protocol.md) and [one-bit plan](bit_plan.md) alongside the first three design notes. After the preceding commands, run the following.

```bash
"$PY" -B scripts/evaluate/libero_next_short.py --part 0 &
first=$!
"$PY" -B scripts/evaluate/libero_next_short.py --part 1 &
second=$!
wait "$first"
wait "$second"
"$PY" -B scripts/evaluate/libero_next_short_score.py
"$PY" -B scripts/evaluate/libero_next_bit.py
"$PY" -B scripts/evaluate/libero_next_latency.py
"$PY" -B scripts/evaluate/libero_next_selected.py --part 0 &
first=$!
"$PY" -B scripts/evaluate/libero_next_selected.py --part 1 &
second=$!
wait "$first"
wait "$second"
"$PY" -B scripts/evaluate/libero_next_view.py
"$PY" -B scripts/evaluate/libero_next_figure.py
```

The final two commands require offscreen rendering and plotting. The restricted macOS session could not initialize CoreGraphics. The same simulator rendered the replay successfully with access to the normal local graphics session. An initial overhead view obscured the package. The figure uses a side view and checks each rendered trajectory against its numerical receipt. The two illustrated pushes are IDs 13 and 1 in the original menu and IDs 14 and 2 in the revised menu. Coordinates on the trajectory graph are the integer-millimeter tracker readings.

In the revised menu the reactive controllers replan at command six, using observations three through six. The shared forced command prefixes match exactly. For the independent audit only, the [one-bit diagnostic](../../scripts/evaluate/libero_next_bit.py) aligns the six samples to the previous nine-step checker with three unused leading zeros. The checker reads only the last four real samples from this view. The primary [revised scoring](../../scripts/evaluate/libero_next_short_score.py) directly reads observations three through six. The [one-bit action table](bit.json) is fit on the 48 training examples. Its threshold is the training median of the final probe's plate y. It requires one comparison at that time and a final goal-indexed table lookup. It was designed after looking at the development results.

## Execution audit

| Stage | Newly simulated actions | Repeated action 0 | Probe strokes | Commands | Summed CPU worker wall time |
|---|---:|---:|---:|---:|---:|
| [Initial placements](families/) | 1,792 | 112 | 336 | 55,440 | 439.36 s |
| [Added sliding cases](slide/) | 896 | 56 | 168 | 27,104 | 234.41 s |
| [New shorter pushes](short/) | 448 | 112 | 0 | 10,192 | 84.49 s |

Repeated action 0 on the last row means the first new motion in the revised menu. Each initial placement includes 44 positioning commands. The two single-threaded workers per stage ran concurrently on local CPU. Times exclude simulator initialization, design trials, scoring and separate replays. The three analysis passes took approximately 0.20, 0.70 and 0.71 s. These are batched analysis times. Single-decision timing is reported separately below. The paired policies share all placement/goal outcomes, training seeds, observation channels and the same physical menu within each condition.

The [supplementary replay](replay.json) checked 24 motions from disk and the first nine commands of the one affected training branch. On that branch the measured horizontal package separation was 45.56 mm at command eight and 59.20 mm at command nine. The [solver warning](numerical_warning.log) occurred after the 45 mm failure threshold was exceeded. Its terminal pose, distance and full-length effort should be discarded for physical interpretation. The failed cargo label remained valid. The uncertain plate-only label could be failure everywhere or success at one of three disjoint targets. All four possibilities produced the same recent, full and displacement development rates in the [validation checks](verification.json). There were no other unsafe branches, and no rejected development placements.

The [first](deployed_0.json) and [second](deployed_1.json) replay workers checked all distinct revised-menu branches selected by 13 rules in the main cargo scoring records, including the one-bit lookup. They reproduced 418 unique motions from 64 states using 9,648 additional commands, with exact matches on each full trajectory, pose, effort and label. These 13 rules exclude the extra flexible-profile feedback check, randomized reservoir and exhaustive privilege bounds. All 485 revised-menu development motions successful for at least one request had at most 2 mm of measured package motion over the last 50 ms. The fixed endpoint remains the scored event.

The [independent checker](../../scripts/evaluate/libero_next_check.py) verifies action choices, physically matched prefixes, realized rewards, paired intervals, per-family state bounds, admissible memory paths and exhaustive upper bounds. Across the three conditions and two objectives it verified 11,520 rule-specific action outcomes and 59,392 irreversible writes. The [six synthetic tests](../../tests/pusht/test_libero_next.py) cover material value, support, stopping eligibility, feasible retention and shared-prefix control. The 16 development setups and 12 training setups are variants of the same canonical scene. No independent test set was opened.

## Inference costs on the revised menu

The [latency check](../../scripts/evaluate/libero_next_latency.py) timed one trajectory at a time with resident templates and recorded positions. All 64 prefixes produced exactly the previously recorded decisions for all six tested rules. Each call produced choices for the three possible goals. We used three warmups per rule followed by one timed call per prefix. Values are microseconds of CPU wall time on this host. We exclude tracking, simulator time, memory allocation for the recorded input stream, fitting, and the shared clock and recent window. Scheduled reads index only their designated positions. The causal approximation recomputes the three visible distances at each step and discards the deleted record. These are Python/NumPy implementation costs under the same access pattern, with no batching across episodes. [Raw times](latency.json)

| Rule | Median µs | 90th percentile µs |
|---|---:|---:|
| Recent | 6.46 | 6.65 |
| Full history | 14.29 | 14.54 |
| FIFO | 9.35 | 9.54 |
| One-bit test | 0.83 | 0.92 |
| Per-stroke response | 11.08 | 11.29 |
| Greedy causal | 1,122.06 | 1,133.85 |
