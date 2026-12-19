"""F1 plate-pushing decision-value screen in LIBERO-Goal on local CPU."""
import argparse
import hashlib
import json
import os
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"runs/physical_libero_20261213"
TASK = "push_the_plate_to_the_front_of_the_stove"
MU = (.60, .95, 1.35)
Y = (.248, .268, .288, .308)
PROFILES = ((.900, 44), (.907, 44), (.912, 60), (.902, 60))
ACTIONS = [(z, t, y) for z, t in PROFILES for y in Y]
PROBES = (.900, .907, .912)
FIT, VAL = tuple(range(13001, 13013)), tuple(range(13013, 13029))
GOALS = (.18, .21, .24)


def sha(x):
    return hashlib.sha256(x.read_bytes() if isinstance(x, Path) else x).hexdigest()


def plan(action_id):
    z, duration, y = ACTIONS[action_id]
    return [((.072, 0., z), 16, .7), ((.09, y, z), duration, .95), ((-.115, y, z), 45, .95)]


def control(position, target, cap):
    v = np.clip((np.asarray(target)-position)/.034, -cap, cap)
    return np.r_[v, 0., 0., 0., -1.]


def evidence(obs, action):
    position = np.rint(obs["robot0_eef_pos"]*1000).astype(int)
    return [*position.tolist(), *np.rint(action*1000).astype(int).tolist()]


class Session:
    def __init__(self):
        import mujoco as mj
        from libero.libero.envs.env_wrapper import ControlEnv
        self.mj = mj
        pkg = Path(os.environ["LIB"])/"libero/libero"
        path = pkg/"bddl_files/libero_goal"/f"{TASK}.bddl"
        self.fixture = pkg/"init_files/libero_goal"/f"{TASK}.pruned_init"
        if sha(path) != "26f22f8ad39a4b2b344b049115c45661a877fa0b4821fb78246725e7e87d8c0b":
            raise ValueError("Unknown BDDL")
        np.random.seed(0)
        random.seed(0)
        self.env = e = ControlEnv(str(path), use_camera_obs=False, has_offscreen_renderer=False,
                                  control_freq=20, hard_reset=False, initialization_noise=None)
        self.model, self.data = m, d = e.sim.model._model, e.sim.data._data
        self.robot = e.robots[0]
        self.pid = m.body("plate_1_main").id
        self.ids = np.where((m.geom_bodyid == self.pid) & (m.geom_contype != 0))[0]
        assert len(self.ids) == 10 and np.all(m.geom_friction[self.ids, 0] == .95)
        self.goal = m.site("main_table_stove_front_region").id
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.n = mj.mj_stateSize(m, self.spec)
        self.count = 0
        self.meta = dict(task=TASK, bddl=sha(path), versions={k: version(k) for k in
            ("libero", "mujoco", "robosuite", "numpy")}, dt=float(m.opt.timestep),
            rate=e.env.control_freq, model=sha(e.sim.model.get_xml().encode()), state_size=self.n,
            command="OSC_POSE", candidate_parameters=ACTIONS, calibration=PROBES,
            protocol=sha(OUT/"protocol.md"), source=sha(Path(__file__)))

    def coefficients(self, mu):
        self.model.geom_friction[self.ids, 0] = mu

    def capture(self):
        x = np.empty(self.n)
        self.mj.mj_getState(self.model, self.data, x, self.spec)
        return x, self.robot.gripper.current_action.copy()

    def restore(self, saved):
        data, grip = saved
        self.mj.mj_setState(self.model, self.data, data.copy(), self.spec)
        e, r = self.env, self.robot
        e.sim.forward()
        c = r.controller
        assert c.impedance_mode == "fixed" and c.interpolator_pos is None and c.interpolator_ori is None
        c.update(force=True)
        c.update_initial_joints(c.joint_pos.copy())
        c.reset_goal()
        r.gripper.current_action = grip.copy()
        e.env.timestep = 0
        e.env.cur_time = float(self.data.time)
        e.env.done = False
        e.env._obs_cache = {}
        for observable in e.env._observables.values():
            observable.reset()
        e._post_process()
        e._update_observables(force=True)
        self.obs = e.env._get_observations()

    def step(self, action):
        obs, reward, end, _ = self.env.step(action)
        self.count += 1
        self.obs = obs
        if bool(end) != self.env.check_success() or bool(end) != bool(reward) or self.env.env.done:
            raise ValueError("Unexpected horizon or reward")
        return float(reward)

    def start(self, family):
        self.coefficients(.95)
        e = self.env
        np.random.seed(family)
        random.seed(family)
        e.seed(family)
        e.env.reset()
        if family == 0:
            import torch
            if sha(self.fixture) != "794beed679b18bbd7d9fb851c81877a974915ad63addff2d5ac5af0607fafac9":
                raise ValueError("Unrecognized fixture")
            state = torch.load(self.fixture, map_location="cpu", weights_only=False)[0]
            self.mj.mj_resetData(self.model, self.data)
            e.set_state(np.asarray(state).copy())
            e.sim.forward()
        self.restore(self.capture())
        initial = self.data.xpos[self.pid].copy()
        for _ in range(20):
            if self.step(np.r_[np.zeros(6), 1.]):
                raise ValueError("Solved at rest")
        for _ in range(38):
            u = control(self.obs["robot0_eef_pos"], (.08, .0, 1.22), .95)
            u[-1] = 1.
            if self.step(u):
                raise ValueError("Solved at approach")
        self.restore(self.capture())
        for _ in range(30):
            if self.step(control(self.obs["robot0_eef_pos"], (.072, 0., .98), .95)):
                raise ValueError("Solved before decision")
        grip = self.robot.gripper.current_action
        np.testing.assert_array_equal(grip, [1., -1.])
        return self.capture(), initial.tolist()

    def recent(self, anchor):
        self.restore(anchor)
        obs = []
        for _ in range(4):
            a = np.r_[np.zeros(6), -1.]
            if self.step(a):
                raise ValueError("Solved before decision")
            obs.append(evidence(self.obs, a))
        return obs, self.capture()

    def contact(self):
        return any((c.geom1 in self.ids and self.finger(c.geom2)) or
                   (c.geom2 in self.ids and self.finger(c.geom1)) for c in self.data.contact)

    def finger(self, i):
        return self.model.geom(i).name.startswith("gripper0_finger")

    def trial(self, state, waypoints, probing=False, render=None):
        self.restore(state)
        effort, n, rr = 0., 0, 0.
        history, hits = [], []
        outside = False
        for target, steps, cap in waypoints:
            for _ in range(steps):
                a = control(self.obs["robot0_eef_pos"], target, cap)
                rr = self.step(a)
                n += 1
                effort += float(a[:3] @ a[:3])
                if probing:
                    history.append(evidence(self.obs, a))
                    hits.append(self.contact())
                x, y, z = self.data.xpos[self.pid]
                outside |= abs(x) > .5 or abs(y) > .6 or z < .85
                if rr:
                    break
            if render is not None:
                render(n)
            if rr:
                break
        p = self.data.xpos[self.pid].copy()
        site = self.data.site_xpos[self.goal]
        np.testing.assert_allclose(site[:2], [-.05, .21], rtol=0, atol=1e-7)
        outcome = dict(success=bool(rr), reward=rr, steps=n, effort=effort, outside=bool(outside),
                       position=p.tolist(), quat=self.data.xquat[self.pid].tolist(),
                       distance=float(np.linalg.norm(p[:2]-site[:2])))
        if probing:
            if rr or n != 40:
                raise ValueError("Truncated calibration")
            outcome.update(signals=history, contact_count=sum(hits))
        return outcome

    def family(self, seed, save):
        before, start = self.count, time.monotonic()
        anchor, initial = self.start(seed)
        siblings, arrays = [], dict(anchor=anchor[0], grip=anchor[1])
        for j, mu in enumerate(MU):
            self.coefficients(mu)
            trials = [self.trial(anchor, [((.072, .0, z), 16, .7), ((.09, .268, z), 24, .95)], True)
                      for z in PROBES]
            recent, decision = self.recent(anchor)
            arrays[f"state_{j}"] = decision[0]
            arrays[f"drive_{j}"] = decision[1]
            results = [self.trial(decision, plan(k)) for k in range(len(ACTIONS))]
            repeat = self.trial(decision, plan(0))
            if repeat != results[0]:
                raise ValueError(("Nondeterministic action replay", seed, mu, results[0], repeat))
            if siblings and siblings[0]["recent"] != recent:
                raise ValueError("Recent inputs differ across siblings")
            siblings.append(dict(mu=mu, probes=trials, recent=recent, choices=results, repeated_id=0))
        self.coefficients(.95)
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Invalid simulation")
        save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save, **arrays)
        return dict(family=seed, metadata=self.meta, initial_plate=initial,
                    state_file_sha256=sha(save), elapsed=time.monotonic()-start,
                    environment_steps=self.count-before, siblings=siblings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", required=True, type=int, choices=(0, *FIT, *VAL))
    parser.add_argument("--work", type=Path, default=ROOT/"build/libero_physical/f1")
    args = parser.parse_args()
    sim = Session()
    try:
        for seed in args.seeds:
            dest = OUT/"families"/f"seed_{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = sim.family(seed, args.work/f"seed_{seed}.npz")
            with dest.open("x") as f:
                f.write(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")
            print(seed, data["elapsed"], data["environment_steps"], [sum(x["success"] for x in s["choices"])
                                                                    for s in data["siblings"]], flush=True)
    finally:
        sim.env.close()


if __name__ == "__main__":
    main()
