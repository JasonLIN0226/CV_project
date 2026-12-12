"""Run calibration branches and prospective episodes for the Panda door-memory experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from bounded_memory.environments.door_gripper import DoorGripper


# Offset (N), positional gain (N/m), damping (Ns/m). Includes two high-gain feedback laws.
CONTROLLERS = [(0., 95., 8.), (2.5, 95., 8.), (5., 95., 8.), (8., 95., 8.), (10.5, 95., 8.),
               (0., 280., 15.), (2.5, 280., 15.), (0., 600., 28.), (2.5, 600., 28.)]
DT = .05
PULL_CLOCKS = 15
PEAK = 14.
IMPULSE = 7.
TOLERANCE = .02
STREAM_LENGTH = 24
SHIFT = 12


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def image_change(after, before):
    return float(np.abs(after.astype(np.int16) - before).mean())


def trial_spec(rng, shifted):
    if shifted:
        friction, damping = rng.uniform(.45, .95), rng.uniform(1.05, 2.2)
    else:
        friction, damping = rng.uniform(.05, .40), rng.uniform(.1, 1.)
    forces = [rng.uniform(1.0, 3.5), rng.uniform(3.8, 7.)]
    rng.shuffle(forces)
    return dict(friction=friction, damping=damping, goal_angle=rng.uniform(.080, .145), forces=forces,
                taps=rng.choice([6, 9], size=2).tolist(), wait=int(rng.choice([9, 12, 15])))


def prefix(robot, spec):
    robot.place()
    robot.set_mechanics(spec["friction"], spec["damping"])
    image = robot.camera()
    records, tap_response, both, other = [], [], [], []
    phases = [(12, None), (spec["taps"][0], spec["forces"][0]), (spec["wait"], None),
              (spec["taps"][1], spec["forces"][1]), (18, None)]
    for n, force in phases:
        before_phase = robot.obs()
        for _ in range(n // 3):
            before = robot.obs()
            for _ in range(3):
                if force is None:
                    s = robot.step(hold=0.)
                else:
                    s = robot.step(force)
                both.append(robot.contacts() == 3)
                other.append(robot.other_contact())
            after_image = robot.camera()
            records.append([0. if force is None else force / 7., 100 * (s - before), 100 * s,
                            image_change(after_image, image), 100 * robot.aperture()])
            image = after_image
        if force is not None:
            tap_response.append((force, 100 * (robot.obs() - before_phase) / (n * DT * force)))
    return dict(records=records, scalar=max(tap_response)[1], goal_cm=100 * robot.radius * np.sin(spec["goal_angle"]),
                bilateral_prefix=float(np.mean(both[12:])), other_prefix=float(np.mean(other[12:]))), image


def pull(robot, index, goal_cm, target_angle, start_image):
    """Execute one selected controller and take observable targets only after each forecast horizon."""
    offset, kp, kd = CONTROLLERS[index]
    start, start_angle = robot.obs(), robot.angle()
    previous = start
    angles, wrist, image_delta, both, other = [], [], [], [], []
    used = work = 0.
    for t in range(1, PULL_CLOCKS + 1):
        s = robot.obs()
        error = goal_cm / 100 - (s - start)
        commanded = offset + kp * error - kd * ((s - previous) / DT)
        available = min(PEAK, max(0., (IMPULSE - used) / DT))
        u = float(np.clip(commanded, -available, available))
        previous = s
        observed = robot.step(u)
        used += abs(u) * DT
        work += robot.last_work
        both.append(robot.contacts() == 3)
        other.append(robot.other_contact())
        angles.append(robot.angle() - start_angle)
        if t in (6, PULL_CLOCKS):
            wrist.append(100 * (observed - start))
            image_delta.append(image_change(robot.camera(), start_image))
    delta = angles[-1]
    contact_fraction = float(np.mean(both))
    return dict(y=wrist + image_delta, delta_angle=delta, goal_error_rad=delta - target_angle,
                success=bool(abs(delta - target_angle) <= TOLERANCE and contact_fraction >= .8),
                bilateral=contact_fraction, other_contact=float(np.mean(other)),
                impulse_ns=used, positive_arm_work_j=work)


def collect(out, shard, count):
    rng = np.random.default_rng(8200 + shard)
    robot = DoorGripper(seed=4100 + shard)
    rows = []
    try:
        for i in range(count):
            spec = trial_spec(rng, False)
            history, last_image = prefix(robot, spec)
            state = robot.snapshot()
            outcomes = []
            for a in range(len(CONTROLLERS)):
                robot.restore(state)
                outcomes.append(pull(robot, a, history["goal_cm"], spec["goal_angle"], last_image))
            rows.append(dict(index=i, shard=shard, validation=i % 5 == 0, spec=spec, history=history, outcomes=outcomes))
            if (i + 1) % 4 == 0:
                print(f"calibration shard {shard} completed {i + 1}/{count} placements", flush=True)
    finally:
        robot.close()
    write(out / f"development_{shard:02}.json", dict(controllers=CONTROLLERS, rows=rows))


def deploy(out, stream):
    from bounded_memory.methods.door_online import ARMS, CONTROLS, Learner

    init = json.loads((out / "initial_models.json").read_text())
    policies = {name: Learner(name, init) for name in (*ARMS, *CONTROLS)}
    rng = np.random.default_rng(50000 + stream)
    policy_rng = np.random.default_rng(70000 + stream)
    robot = DoorGripper(seed=60000 + stream)
    source_rows = []
    for file in sorted(out.glob("development_*.json")):
        source_rows.extend(r for r in json.loads(file.read_text())["rows"] if not r["validation"])
    replay_rng = np.random.default_rng(90000 + stream)
    episodes = []
    try:
        for k in range(STREAM_LENGTH):
            spec = trial_spec(rng, shifted=k >= SHIFT)
            history, image = prefix(robot, spec)
            state = robot.snapshot()
            uniforms = policy_rng.random(len(history["records"]))
            # Every arm commits its forecast and action before any candidate outcome is measured.
            decisions = {name: policy.plan(history, uniforms) for name, policy in policies.items()}
            if k == 0:
                for name in (*ARMS[1:], "source_replay"):
                    np.testing.assert_array_equal(decisions[name]["forecast"], decisions["frozen"]["forecast"])
                    assert decisions[name]["action"] == decisions["frozen"]["action"]
            outcomes = {}
            factual_by_action = {}
            for name, decision in decisions.items():
                a = decision["action"]
                robot.restore(state)
                factual = pull(robot, a, history["goal_cm"], spec["goal_angle"], image)
                if a in factual_by_action:
                    np.testing.assert_allclose(factual["y"], factual_by_action[a]["y"], rtol=0, atol=1e-8)
                    assert abs(factual["delta_angle"] - factual_by_action[a]["delta_angle"]) < 1e-8
                factual_by_action[a] = factual
                policy = policies[name]
                prequential_loss = policy.measure(decision, factual["y"])
                if name == "source_replay":
                    source = source_rows[replay_rng.integers(len(source_rows))]
                    u = replay_rng.random(len(source["history"]["records"]))
                    old = policy.plan(source["history"], u)
                    policy.observe(old, source["outcomes"][old["action"]]["y"])
                elif name in ("selector", "reader", "joint"):
                    # Match the source-replay forward-call budget on the factual, bounded context.
                    forecasts, _, _ = policy.model.predict(decision["x"])
                    np.testing.assert_allclose(forecasts[a], decision["forecast"], rtol=0, atol=1e-12)
                    policy.observe(decision, factual["y"])
                outcomes[name] = dict(**factual, action=a, forecast=decision["forecast"].tolist(),
                                      kept=decision["kept"], weights_before=decision["weights"].tolist(),
                                      adapter_norm_before=decision["adapter_norm"], sensor_loss=prequential_loss)
            # Extra simulations below are available only to the evaluator, after every update.
            feasible = dict(factual_by_action)
            for a in range(len(CONTROLLERS)):
                if a not in feasible:
                    robot.restore(state)
                    feasible[a] = pull(robot, a, history["goal_cm"], spec["goal_angle"], image)
            episodes.append(dict(episode=k, shifted=k >= SHIFT, spec=spec, goal_cm=history["goal_cm"],
                                 bilateral_prefix=history["bilateral_prefix"], other_prefix=history["other_prefix"],
                                 outcomes=outcomes, candidate_success=[feasible[a]["success"] for a in range(len(feasible))],
                                 extra_evaluator_branches=len(feasible)-len(factual_by_action)))
            if (k + 1) % 4 == 0:
                print(f"deployment sequence {stream} completed {k + 1}/{STREAM_LENGTH} episodes", flush=True)
    finally:
        robot.close()
    write(out / f"deployment_{stream:02}.json", dict(stream=stream, shift_at=SHIFT, episodes=episodes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["collect", "fit", "deploy", "report"])
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.stage == "collect":
        collect(args.out, args.index, args.count)
    elif args.stage == "fit":
        from bounded_memory.methods.door_online import fit
        fit(args.out, len(CONTROLLERS))
    elif args.stage == "deploy":
        deploy(args.out, args.index)
    else:
        from bounded_memory.methods.door_online import report
        report(args.out)


if __name__ == "__main__":
    main()
