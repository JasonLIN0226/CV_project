"""Optional headless regeneration of the two-puck FetchSlide physical outcomes."""
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from . import fetch


# Training log-travel and log-impulse statistics from fetch_pairing_20261214/pickup_panel.json.
SHIFT = np.array([-.9985091542355579, .3703371921869003])
SCALE = np.array([.3630328317511334, .4902316125518884])
STOCK = np.array(list(product([.04, .065, .11, .185], [.85, 1.30, 2., 3.10])))
DEFAULT = np.array([[.1, 2.], [.1, 2.]])
ORDER = {"train": 731140, "dev": 89571, "neural": 190913, "critic": 190915}


class _Simulator:
    def __init__(self):
        import gymnasium as gym
        import gymnasium_robotics
        import mujoco as mj

        gym.register_envs(gymnasium_robotics)
        self.mj = mj
        e = self.env = gym.make("FetchSlide-v4").unwrapped
        # Duplicate the puck in memory. Keep the installed robot and mesh assets untouched.
        path = Path(e.fullpath)
        xml = path.read_text()
        for part in ("../stls/fetch", "../textures", "shared.xml", "robot.xml"):
            xml = xml.replace(f'"{part}"', f'"{(path.parent / part).resolve()}"')
        puck = re.search(r'<body name="object0".*?</body>', xml, re.DOTALL)[0]
        e.model = mj.MjModel.from_xml_string(xml.replace(puck, puck + puck.replace("object0", "object1")))
        e.data = mj.MjData(e.model)
        e._model_names = e._utils.MujocoModelNames(e.model)
        e._utils.reset_mocap_welds(e.model, e.data)
        e.initial_qpos = np.r_[e.initial_qpos, [1.4, .75, .42, 1., 0., 0., 0.]]
        e.initial_qvel = np.r_[e.initial_qvel, np.zeros(6)]
        e.model.geom("table0").friction[0] = .02
        self.table = e.model.geom("table0").id
        self.geoms = [e.model.geom(f"object{i}").id for i in range(2)]
        self.bodies = [e.model.body(f"object{i}").id for i in range(2)]
        self.inertia = e.model.body_inertia[self.bodies].copy()
        self.integration = mj.mjtState.mjSTATE_INTEGRATION

    def _material(self, parts):
        model = self.env.model
        model.body_mass[self.bodies] = parts[:, 1]
        model.body_inertia[self.bodies] = self.inertia * parts[:, 1, None] / 2
        model.geom_friction[self.geoms, 0] = parts[:, 0]
        self.mj.mj_setConst(model, self.env.data)

    def _setup(self, seed, solo=None):
        e = self.env
        self._material(DEFAULT)
        e.reset(seed=seed)
        rng = np.random.default_rng(seed)
        x, y, _ = e.initial_gripper_xpos
        origin = np.array([x + .095 + rng.uniform(-.002, .002), y + rng.uniform(-.001, .001), .420])
        for i in range(2):
            joint = e.data.joint(f"object{i}:joint")
            offset = [.20*i, 0, 0] if solo is None else ([0, 0, 0] if i == solo else [.15, .28, 0])
            joint.qpos[:] = [*(origin + offset), 1., 0., 0., 0.]
            joint.qvel[:] = 0.
        self.mj.mj_forward(e.model, e.data)
        for _ in range(6):
            e.step(np.zeros(4))
        state = np.empty(self.mj.mj_stateSize(e.model, self.integration))
        self.mj.mj_getState(e.model, e.data, state, self.integration)
        return state

    def _stroke(self, state, parts, solo=None):
        self._material(parts)
        e, mj = self.env, self.mj
        mj.mj_setState(e.model, e.data, state, self.integration)
        mj.mj_forward(e.model, e.data)
        start = e.data.xpos[self.bodies, 0].copy()
        speed = .85 if solo is None else .65
        force, impulse = np.zeros(6), np.zeros(3)
        contact = violation = False
        for step in range(1, 27):
            e._set_action(np.array([speed if step * speed <= 4.45 else 0., 0., 0., 0.]))
            for _ in range(e.n_substeps):
                mj.mj_step(e.model, e.data)
                for j, (a, b) in enumerate(e.data.contact.geom):
                    if solo is None:
                        contact |= a in self.geoms and b in self.geoms and a != b
                    elif self.geoms[solo] in (a, b) and self.table not in (a, b):
                        mj.mj_contactForce(e.model, e.data, j, force)
                        direction = 1 if b == self.geoms[solo] else -1
                        impulse += direction * e.model.opt.timestep * (force[:3] @ e.data.contact[j].frame.reshape(3, 3))
            e._step_callback()
            pos = e.data.xpos[self.bodies]
            off = abs(pos[:, :2] - e.model.body("table0").pos[:2]) > e.model.geom_size[self.table, :2]
            violation |= off.any() or (pos[:, 2] < .39).any()
        travel = pos[:, 0] - start
        if solo is not None:
            return travel[solo], impulse[0]
        return contact and not violation and (abs(travel - [.28, .17]) <= .03).all()

    def simulate(self, seed, centers):
        material = STOCK * np.random.default_rng(seed + 140633).uniform(.97, 1.03, (2, 16, 2))
        probes = np.empty((2, 16, 2))
        for side in range(2):
            state = self._setup(seed, side)
            parts = DEFAULT.copy()
            for i, profile in enumerate(material[side]):
                parts[side] = profile
                probes[side, i] = self._stroke(state, parts, side)
        z = (np.log(np.maximum(.001, probes)) - SHIFT) / SCALE
        codes = ((z[..., None, :] - centers)**2).sum(-1).argmin(-1)
        state = self._setup(seed)
        hits = np.empty((16, 16), bool)
        for i, j in np.ndindex(hits.shape):
            hits[i, j] = self._stroke(state, material[[0, 1], [i, j]])
        return codes, hits


def replay(root: Path, split="critic", indices=(0,)):
    """Re-execute all physical branches on a set of zero-based fixture indices."""
    data = fetch.load(root, split)
    start, count, repeats = fetch.SPLITS[split]
    ids = np.asarray(list(indices))
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or ids.min() < 0
            or ids.max() >= count or len(set(ids)) != len(ids)):
        raise ValueError(f"Expected unique setup indices in [0, {count})")
    orders = np.random.default_rng(ORDER[split]).random((count, repeats, 2, 16)).argsort(-1)[..., :8]
    sim = _Simulator()
    commands = 0
    try:
        with np.load(Path(root) / f"{split}.npz", allow_pickle=False) as archive:
            for index in ids.tolist():
                codes, hits = sim.simulate(start + index, data.centers)
                order = orders[index]
                if np.unique(16 * order[:, 0, :, None] + order[:, 1, None, :]).size != 256:
                    raise ValueError("Recorded inventories do not cover all loads")
                x = np.take_along_axis(codes[None], order, axis=2).reshape(repeats, 16)
                x = (x + 16 * np.arange(16)).astype(np.uint8)
                y = hits[order[:, 0, :, None], order[:, 1, None, :]].reshape(repeats, 64)
                rows = slice(index * repeats, (index + 1) * repeats)
                np.testing.assert_array_equal(x, data.tokens[rows])
                np.testing.assert_array_equal(y, data.outcomes[rows])
                live = replace(data, tokens=x, outcomes=y, fixtures=data.fixtures[rows])
                for key in archive.files:
                    if key.endswith("_action"):
                        memory = archive[key.removesuffix("_action") + "_memory"][rows]
                        np.testing.assert_array_equal(memory, np.take_along_axis(x, memory >> 4, 1))
                        action = live.forecast(memory >> 4).argmax(1)
                        np.testing.assert_array_equal(action, archive[key][rows])
                        commands += repeats
    finally:
        sim.env.close()
    n = len(ids)
    return dict(split=split, seeds=[start + i for i in ids.tolist()], probes=32*n, launches=256*n,
                inventories=repeats*n, outcomes=64*repeats*n, commands=commands)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("evidence/fetch"))
    cli.add_argument("--split", choices=fetch.SPLITS, default="critic")
    cli.add_argument("--indices", nargs="+", type=int, default=[0])
    args = cli.parse_args()
    print(json.dumps(replay(args.root, args.split, args.indices)))
