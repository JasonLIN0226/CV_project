# Reproducing the contact-feedback comparison

[Pilot plan](servo.md) · [Fixed controls](servo_protocol.md) · [Pilot results](servo_pilot.json) · [Training decisions](servo_rule.json)

The inputs are the original [load experiment](load.md) and its verified `load_train.npz` and `load_dev.npz` banks in `build/fetch_qualification/`. Each source loader checks the bank, controller, tracking code, loader and protocol against the corresponding original receipt. All physics runs here used the local FetchSlide environment, three CPU workers at most, no external inference and no GPU. Native FetchSlide supplies the robot and simulator. The contacts, surface, insert, starting pose, launch trajectory and goals define a deliberate task variant.

The first nine training resets were used to choose a prefix. The six candidates consumed 7,776 26-step simulator shots. The chosen prefix required a further 12,528 shots for the other 87 training resets. Prefixes and constant-amplitude branches were checked against the matching stored trajectories. The selected data cover 96 resets with nine siblings each, including the pilot. Six-fold training success for the chosen features was 34.54% compared with 31.30% for an unconditional suffix per goal. These are tuning metrics.

Within the final shot, the controller measures the four most recent puck positions after the seventh gripper command. It computes three successive planar displacements. The training split supplies a standard deviation for each coordinate, floored at 0.001 mm. The rule averages success among 31 nearest training traces, including all ties. It chooses the lowest-index suffix maximizing estimated success for the requested goal and stores that ID in four bits. The same command schedule then finishes within the shared travel cap. A second feedback rule rounds gripper and puck positions to 0.1 mm before computing displacements and the final relative pose. That rule changes the sensor representation too, so the difference between the two feedback scores is descriptive.

The goal-only tap controller uses one unconditional fitted suffix per goal. The stationary policy receives exactly four poses before the shot and fits a 255-neighbour rule on training fixtures. It cannot differentiate siblings. The baseline constant-drive policy uses the best empirical fit for each request in the original 16-action menu.

## Commands

Run from the repository root. For a clean rebuild, use a separate output tree containing the same source files, original load study and new Markdown protocols. The servo data remain under `build/fetch_qualification/servo/`. The scripts verify existing files before reuse. The JSON receipts preserve individual family scores, motions and checksums. The time values and receipt hashes can differ in a new environment.

```bash
set -eu
export PY=/private/tmp/cvwm-fetch-env/bin/python
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PY" scripts/evaluate/physical_fetch_servo.py
"$PY" scripts/evaluate/physical_fetch_servo_fit.py
tap=$("$PY" -c 'import json; print(json.load(open("runs/physical_fetch_20261213/servo_pilot.json"))["selected"])')
"$PY" scripts/evaluate/physical_fetch_servo.py --tap "$tap"
"$PY" scripts/evaluate/physical_fetch_servo_test.py train
"$PY" scripts/evaluate/physical_fetch_servo_test.py dev
"$PY" scripts/evaluate/physical_fetch_servo_audit.py
"$PY" scripts/evaluate/physical_fetch_servo_diagnostics.py
```

The controller-selection script is hashed before the development stage. A changed script or training artifact invalidates that run. Each of the 432 development siblings has one execution with the feedback function active at the decision tick, selecting a deterministic goal by reset and sibling. The replay independently executes all 16 suffixes under the same state. Every goal can be scored exactly by indexing the suffix selected from the shared measured prefix. These goals are correlated within sibling. Intervals therefore resample all siblings and goals jointly within each reset.
