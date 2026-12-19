"""Loaded plate transport from saved LIBERO Panda controller states."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from scripts.evaluate import physical_libero as f

OUT = f.ROOT / 'runs/libero_next_20261214'
WORK = f.ROOT / 'build/libero_next_20261214'
FIT = range(15101, 15113)
VAL = range(15113, 15129)
MATERIALS = [(a, b) for a in (.24, 1.05) for b in (.08, 1.10)]
PROFILES = ((.900, .84, 15), (.904, .83, 12), (.908, .84, 10), (.912, .83, 9))
ACTIONS = [(h, c, n + j) for h, c, n in PROFILES for j in (0, 3, 6, 9)]
GOALS = np.array([.18, .21, .24])
PROBES = [(PROFILES[j][0], PROFILES[j][1], 11) for j in (0, 2, 3)]


def criteria(pos, seated, lost, unsafe, outside):
    p, b = np.array(pos)
    aboard = seated and not lost and not unsafe and np.linalg.norm(p[:2] - b[:2]) <= .018
    def scores(v, ok):
        return ((np.abs(v[1] - GOALS) <= .008) & (abs(v[0] - .075) <= .030) & ok).tolist()
    return dict(success=scores(b, aboard), plate_only=scores(p, not outside),
                gap=float(np.linalg.norm(p[:2] - b[:2])),
                distance=np.hypot(b[0] - .075, b[1] - GOALS).tolist())


class Tray(f.Session):
    def __init__(self):
        super().__init__()
        self.origin = self.start(0)[0]
        m = self.model
        self.box = m.body('cream_cheese_1_main').id
        self.objects = [self.pid, self.box]
        self.bids = np.flatnonzero((m.geom_bodyid == self.box) & (m.geom_contype != 0))
        assert self.bids.size == 1
        self.joints = m.jnt_qposadr[m.body_jntadr[self.objects]]
        m.body_mass[self.objects] *= 10.
        m.body_inertia[self.objects] *= 10.
        self.mj.mj_setConst(m, self.data)
        self.restore(self.origin)
        self.meta.update(masses=m.body_mass[self.objects].tolist(), inertia=m.body_inertia[self.objects].tolist(),
                         candidates=ACTIONS, probes=PROBES, materials=MATERIALS)

    def change(self, a, b, priority=True):
        self.model.geom_friction[self.ids, 0] = a
        self.model.geom_friction[self.bids, 0] = b
        self.model.geom_priority[self.ids] = int(priority)
        self.model.geom_priority[self.bids] = int(priority) * 2

    def read(self):
        return np.rint(self.data.xpos[self.objects, :2].ravel() * 1000).astype(np.int16).tolist()

    def support(self):
        m = self.model.geom_bodyid
        return any({m[c.geom1], m[c.geom2]} == {self.pid, self.box} for c in self.data.contact)

    def command(self, y, z, cap):
        a = f.control(self.obs['robot0_eef_pos'], (.075, y, z), cap)
        a[-1] = 1.
        self.step(a)
        return a[:3]

    def place(self, seed):
        self.change(.95, .95, False)
        self.restore(self.origin)
        p, b = self.joints
        u, v = np.random.default_rng(seed).uniform(-.004, .004, (2, 2))
        xy = [.075, .09] + u
        self.data.qpos[p:p + 2] = xy
        self.data.qpos[b:b + 3] = [*(xy + v), .935]
        self.restore(self.capture())
        for _ in range(24):
            self.command(0., 1.01, .8)
        history = []
        for _ in range(20):
            a = self.command(0., .901, .8)
            history.append((self.read(), a.tolist()))
        assert self.support() and not self.contact()
        return self.capture(), history[-4:], [u.tolist(), v.tolist()]

    def transit(self, snapshot, stroke):
        self.restore(snapshot)
        height, cap, steps = stroke
        y = .35
        trajectory, commands = [], []
        outside = loss = unsafe = False
        contacts = 0
        for t in range(steps + 9):
            if t == steps:
                y, height, cap = self.obs['robot0_eef_pos'][1] - .01, 1.02, .8
            a = self.command(y, height, cap)
            trajectory.append(self.read())
            commands.append(a.tolist())
            p, b = self.data.xpos[self.objects]
            loss |= bool(np.linalg.norm(p[:2] - b[:2]) > .045)
            outside |= bool(abs(p[0]) > .5 or abs(p[1]) > .6 or p[2] < .85)
            unsafe |= bool(outside or abs(b[0]) > .5 or abs(b[1]) > .6 or b[2] < .85)
            contacts += self.contact()
        pos = self.data.xpos[self.objects].tolist()
        seated = self.support()
        return dict(trace=trajectory, drive=commands, effort=float(np.square(commands).sum()),
                    contacts=contacts, position=pos, quat=self.data.xquat[self.objects].tolist(),
                    loss=loss, unsafe=unsafe, outside=outside, seated=seated,
                    **criteria(pos, seated, loss, unsafe, outside))

    def run(self, seed):
        start, initial = time.monotonic(), self.count
        state, history, offsets = self.place(seed)
        cache = WORK / f'state_{seed}.npz'
        np.savez_compressed(cache, snapshot=state[0], gripper=state[1],
                            body_pos=self.model.body_pos, body_quat=self.model.body_quat)
        episodes = []
        for a, b in MATERIALS:
            self.change(a, b)
            self.restore(state)
            assert self.read() == history[-1][0]
            probes = [self.transit(state, x) for x in PROBES]
            trials = [self.transit(state, x) for x in ACTIONS]
            assert trials[0] == self.transit(state, ACTIONS[0])
            for j in range(4):
                part = trials[4*j:4*(j+1)]
                n = ACTIONS[4*j][2]
                for x in part[1:]:
                    assert x['trace'][:n] == part[0]['trace'][:n]
            episodes.append(dict(pair=[a, b], recent=history, probes=probes, trials=trials, repeated_id=0))
        result = dict(seed=seed, offsets=offsets, hash=f.sha(cache), meta=self.meta, episodes=episodes,
                      source=f.sha(Path(__file__)), protocol=f.sha(OUT / 'protocol.md'),
                      steps=self.count-initial, seconds=time.monotonic()-start)
        dst = OUT / 'families' / f'seed_{seed}.json'
        with dst.open('x') as file:
            file.write(json.dumps(result, separators=(',', ':'), allow_nan=False)+'\n')
        print(seed, result['steps'], round(result['seconds'], 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--part', type=int, choices=(0, 1), required=True)
    args = p.parse_args()
    s = Tray()
    try:
        for seed in (*FIT, *VAL)[args.part::2]:
            if not (OUT / 'families' / f'seed_{seed}.json').exists():
                s.run(seed)
    finally:
        s.env.close()


if __name__ == '__main__':
    main()
