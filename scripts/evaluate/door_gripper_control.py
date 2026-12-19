"""Run a real two-finger handle contact through a single continuous robosuite trial."""
import argparse
import json
from pathlib import Path

import numpy as np

from bounded_memory.environments.door_gripper import DoorGripper


def grasp_geometry(robot):
    d, m = robot.data, robot.model
    center = d.geom_xpos[robot.handle]
    axes = d.geom_xmat[robot.handle].reshape(3, 3)
    contacts = [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact]
    tips = {m.geom(i).name: np.round(axes.T @ (d.geom_xpos[i] - center), 3).tolist()
            for i in range(m.ngeom) if 'pad_collision' in m.geom(i).name}
    return dict(handle=center.round(3).tolist(), handle_size=m.geom_size[robot.handle].tolist(),
                tips_in_handle_frame=tips, finger_qpos=d.qpos[robot.finger_q].round(3).tolist(),
                angle=round(robot.angle(), 4), contacts=sorted(set(contacts)))


def trace(robot, force, gain=95., damping=8., goal_angle=.15, debug=False):
    observations, angles, contacts, efforts = [], [], [], []
    goal = robot.radius * np.sin(goal_angle)
    if debug:
        print("at reset", grasp_geometry(robot), flush=True)
    for phase, clocks in (("grip", 12), ("probe", 7), ("return", 24), ("pull", 10)):
        for _ in range(clocks):
            s = robot.obs()
            speed = (s - observations[-2]) / 0.05 if len(observations) >= 2 else 0.
            u = 3.5 if phase == "probe" else 0.
            if phase == "pull":
                u = np.clip(force + gain * (goal - s) - damping * speed, -9., 9.)
            observations.append(robot.step(u, hold=0. if phase in ("return", "grip") else None))
            angles.append(robot.angle())
            contacts.append(robot.contacts())
            efforts.append(float(u))
        if debug:
            print(phase, grasp_geometry(robot), flush=True)
    return dict(wrist_m=observations, angle_rad=angles, fingers=contacts, force_n=efforts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    robot = DoorGripper(seed=17)
    rows = []
    try:
        base = robot.place()
        for friction, damping in ((0.05, 0.1), (0.35, 1.0), (0.8, 2.0)):
            robot.set_mechanics(friction, damping)
            for force in (0., 3., 6.):
                robot.restore(base)
                row = trace(robot, force, debug=not rows)
                rows.append(dict(friction=friction, damping=damping, force=force, **row))
                print(f"{friction=} {damping=} {force=} wrist {[round(row['wrist_m'][i], 4) for i in (11,18,42,52)]} "
                      f"angle {[round(row['angle_rad'][i], 4) for i in (11,18,42,52)]} "
                      f"both fingers {np.mean(np.array(row['fingers'][11:]) == 3):.2f}", flush=True)
    finally:
        robot.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
