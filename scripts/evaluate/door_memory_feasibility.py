"""Check whether hidden hinge mechanics change the useful pull in a robosuite Door scene."""

import argparse
import itertools
import json
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np
import robosuite


FRICTIONS = (0.05, 0.35)
DAMPINGS = (0.1, 1.0)
TORQUES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
DURATION = 0.30
TARGET = 0.15  # Desired increase in angle, in radians.
PROBE = 0.75
GAINS = list(itertools.product((5., 10., 20., 40., 80.), (0., 0.5, 1., 2.)))


def pulse(model, initial, joint, torque=0.0, *, gains=None):
    data = mujoco.MjData(model)
    data.qpos[:] = initial
    mujoco.mj_forward(model, data)
    hinge, position = model.jnt_dofadr[joint], model.jnt_qposadr[joint]
    dt = model.opt.timestep
    interval = round(0.05 / dt)
    last = initial[position]
    for k in range(round(DURATION / dt)):
        if gains is not None and k % interval == 0:
            angle = data.qpos[position]
            speed = (angle - last) / (interval * dt)
            error = initial[position] + TARGET - angle
            torque = np.clip(gains[0] * error - gains[1] * speed, -max(TORQUES), max(TORQUES))
            last = angle
        # Support the stationary arm against gravity during the isolated hinge test.
        data.qfrc_applied[:] = data.qfrc_bias
        data.qfrc_applied[hinge] = torque
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return data


def feedback_check(rows, placements):
    measurements = np.array([row["feedback_displacement_rad"] for row in rows])
    errors = (measurements - TARGET).reshape(placements, len(FRICTIONS) * len(DAMPINGS), len(GAINS))
    development, check = errors[:placements // 2], errors[placements // 2:]
    common = int(np.square(development).mean((0, 1)).argmin())
    oracle = np.square(development).mean(0).argmin(1)
    matched = check[:, np.arange(len(oracle)), oracle]
    def metrics(e):
        return dict(rmse_rad=float(np.sqrt(np.square(e).mean())),
                    within_002_rad=float((np.abs(e) <= 0.02).mean()))
    return dict(tune_placements=len(development), check_placements=len(check),
                control_period_seconds=0.05, peak_torque_nm=max(TORQUES), gain_grid=GAINS,
                common_gains=GAINS[common], common=metrics(check[:, :, common]),
                regime_oracle_gains=[GAINS[i] for i in oracle], regime_oracle=metrics(matched))


def run(n_placements, rgb):
    env = robosuite.make("Door", robots="Panda", use_latch=False, use_camera_obs=False,
                         use_object_obs=False, has_renderer=False, has_offscreen_renderer=False,
                         hard_reset=False, initialization_noise=None, seed=17)
    model = env.sim.model._model
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, env.door.joints[0])
    hinge = model.jnt_dofadr[joint]
    position = model.jnt_qposadr[joint]
    renderer = mujoco.Renderer(model, height=128, width=128) if rgb else None
    scene_options = mujoco.MjvOption()
    scene_options.geomgroup[0] = 0
    scene_options.geomgroup[1] = 1

    def camera(data):
        renderer.update_scene(data, camera="agentview", scene_option=scene_options)
        return renderer.render().copy()

    rows = []
    try:
        for placement in range(n_placements):
            env.reset()
            initial = env.sim.data.qpos.copy()
            initial[position] = 0.04
            reference_image = None
            for friction, damping in itertools.product(FRICTIONS, DAMPINGS):
                model.dof_frictionloss[hinge] = friction
                model.dof_damping[hinge] = damping
                at_rest = mujoco.MjData(model)
                at_rest.qpos[:] = initial
                mujoco.mj_forward(model, at_rest)
                image_at_rest = camera(at_rest) if rgb else None
                if rgb and reference_image is None:
                    reference_image = image_at_rest
                row = dict(placement=placement, friction=friction, damping=damping,
                           displacement_rad=[])
                if rgb:
                    row["initial_pixel_values_changed"] = int(np.count_nonzero(image_at_rest != reference_image))
                for torque in TORQUES:
                    after = pulse(model, initial, joint, torque)
                    row["displacement_rad"].append(float(after.qpos[position] - initial[position]))
                    if rgb and torque == PROBE:
                        image = camera(after)
                        row["probe_rgb_mean_absolute_change"] = float(
                            np.abs(image.astype(float) - image_at_rest).mean())
                        if friction == FRICTIONS[0] and damping == DAMPINGS[0]:
                            reference_probe = image
                        row["probe_pixels_changed_vs_light_hinge"] = int(
                            np.any(image != reference_probe, axis=2).sum())
                if not rgb:
                    row["feedback_displacement_rad"] = [
                        float(pulse(model, initial, joint, gains=g).qpos[position] - initial[position])
                        for g in GAINS]
                rows.append(row)
    finally:
        if renderer is not None:
            renderer.close()
        env.close()

    endpoints = np.array([row["displacement_rad"] for row in rows])
    if not np.isfinite(endpoints).all():
        raise RuntimeError("Nonfinite hinge angle")
    error = (endpoints - TARGET) ** 2
    common_index = int(error.mean(axis=0).argmin())
    costs_by_regime = error.reshape(n_placements, len(FRICTIONS) * len(DAMPINGS), len(TORQUES)).mean(axis=0)
    best_pulses = costs_by_regime.argmin(axis=1)
    return dict(simulator={"robosuite": version("robosuite"), "mujoco": mujoco.__version__},
                seed=17, placements=n_placements, pulses_nm=TORQUES, probe_nm=PROBE,
                duration_seconds=DURATION, target_displacement_rad=TARGET, rgb=rgb,
                common_best_pulse_nm=TORQUES[common_index], common_rmse_rad=float(np.sqrt(error[:, common_index].mean())),
                regime_oracle_rmse_rad=float(np.sqrt(costs_by_regime.min(axis=1).mean())),
                regime_best_pulse_nm=[TORQUES[i] for i in best_pulses],
                recent_angle_feedback=None if rgb else feedback_check(rows, n_placements),
                max_unforced_drift_rad=float(np.abs(endpoints[:, 0]).max()), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--placements", type=int, default=8)
    parser.add_argument("--rgb", action="store_true")
    args = parser.parse_args()
    if args.placements < 2:
        parser.error("at least two placements are needed to tune and check feedback")
    report = run(args.placements, args.rgb)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
