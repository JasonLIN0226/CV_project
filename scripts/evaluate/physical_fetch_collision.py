"""Paired transfer from independent contact probes to a joint two-puck launch."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from pathlib import Path
import re
import json
import numpy as np

from scripts.evaluate import physical_fetch_launch as L

mj = L.mj
SPEED_IDS = np.array([4, 6, 7, 8, 10, 11, 12, 14])
TARGETS = np.arange(.060, .261, .050)
ENV = None


def env():
    global ENV
    if ENV is None:
        e = L.gym.make('FetchSlide-v4').unwrapped
        path = Path(e.fullpath)
        text = path.read_text()
        for p in ['../stls/fetch','../textures','shared.xml','robot.xml']:
            text = text.replace('"'+p+'"', '"'+str((path.parent/p).resolve())+'"')
        puck = re.search(r'<body name="object0".*?</body>', text, re.DOTALL)[0]
        text = text.replace(puck, puck+puck.replace('object0','object1'))
        e.model = mj.MjModel.from_xml_string(text)
        e.data = mj.MjData(e.model)
        e._model_names = e._utils.MujocoModelNames(e.model)
        e._utils.reset_mocap_welds(e.model, e.data)
        e.initial_qpos = np.r_[e.initial_qpos,[1.4,.75,.42,1.,0,0,0]]
        e.initial_qvel = np.r_[e.initial_qvel,np.zeros(6)]
        e.model.geom('table0').friction[0] = .02
        e.puck_geom = tuple(e.model.geom('object'+str(i)).id for i in range(2))
        e.ids = [e.model.body('object'+str(i)).id for i in range(2)]
        e.base_inertia = e.model.body_inertia[e.ids].copy()
        ENV = e
    return ENV


def set_physics(e, profile):
    e.model.body_mass[e.ids] = profile[:, 1]
    e.model.body_inertia[e.ids] = e.base_inertia*profile[:, 1, None]/2
    for i, g in enumerate(e.puck_geom):
        e.model.geom_friction[g, 0] = profile[i, 0]
    mj.mj_setConst(e.model, e.data)


def sensor(e):
    return np.r_[L.sensor(e)[:3], e.data.xpos[e.ids].ravel()]


def fixture(e, seed, active=None):
    set_physics(e, np.array([[.10, 2.], [.10, 2.]]))
    L.setup(e, seed, np.random.default_rng(seed))
    p = e.data.joint('object0:joint').qpos[:3].copy()
    for i in range(2):
        q = e.data.joint('object'+str(i)+':joint')
        shift = ([i*.20, 0., 0.] if active is None else
                 ([0., 0., 0.] if active==i else [.15, .28, 0.]))
        q.qpos[:] = [*(p+shift), 1., 0., 0., 0.]
        q.qvel[:] = 0.
    mj.mj_forward(e.model, e.data)
    observations = []
    for _ in range(6):
        e.step(np.zeros(4))
        observations.append(sensor(e))
    history = np.array(observations[-4:])
    np.testing.assert_allclose(history[-1, :3], e.initial_gripper_xpos, atol=.02, rtol=0.)
    return L.snapshot(e), history


def shot(e, state, speed):
    L.restore(e, state)
    start = sensor(e)
    trace = []
    for t in range(26):
        a = speed if (t+1)*speed<=4.45+1.e-12 else 0.
        e.step(np.array([a,0.,0.,0.]))
        trace.append([*sensor(e), *e.data.xquat[e.ids].ravel(), a])
    return np.array(trace), start


def monitored(e):
    g0, g1 = e.puck_geom
    allowed = {g0, g1, e.model.geom("table0").id, e.model.geom("floor0").id}
    flags = np.zeros(3, bool)
    def step(action):
        for _ in range(e.n_substeps):
            mj.mj_step(e.model, e.data)
            for a,b in e.data.contact.geom:
                if g1 == a or g1 == b:
                    other = a if b==g1 else b
                    flags[0] |= other==g0
                    flags[1] |= other not in allowed
                if g0 == a or g0 == b:
                    flags[2] |= (a if b==g0 else b) not in allowed
    e._mujoco_step = step
    return flags


def family(seed):
    e = env()
    if '_mujoco_step' in vars(e):
        del e._mujoco_step
    rng = np.random.default_rng(seed+613)
    profiles = np.exp(rng.uniform(np.log([.03,1.2]), np.log([.20,3.]), (2,3,2)))
    order = rng.permutation(16)
    probes = []
    for active in range(2):
        state, h = fixture(e, seed, active)
        rows = []
        for prof in profiles[active]:
            pair = np.array([[.1,2.],[.1,2.]])
            pair[active] = prof
            set_physics(e, pair)
            hits = []
            for j in SPEED_IDS:
                path, recent = shot(e, state, L.SPEEDS[j])
                np.testing.assert_array_equal(recent, h[-1])
                hits.append(path)
            rows.append(hits)
        probes.append(dict(history=h, state=state, traces=np.array(rows)))
    state, history = fixture(e, seed)
    flags = monitored(e)
    histories, contacts = [], []
    for i in range(9):
        pair = profiles[[0,1], [i//3, i%3]]
        set_physics(e, pair)
        options, touched = [], []
        for speed in L.SPEEDS:
            flags[:] = False
            trace, recent = shot(e, state, speed)
            np.testing.assert_array_equal(recent, history[-1])
            options.append(trace)
            touched.append(flags.copy())
        j = (seed+3*i)%16
        set_physics(e, pair)
        flags[:] = False
        rep, recent = shot(e, state, L.SPEEDS[j])
        np.testing.assert_array_equal(rep, options[j])
        np.testing.assert_array_equal(flags, touched[j])
        histories.append(options)
        contacts.append(touched)
    del e._mujoco_step
    trace = np.array(histories)
    pos = trace[..., 3:9].reshape(9,16,26,2,3)
    half = e.model.geom('table0').size[:2]
    exit_table = (abs(pos[..., :2]-e.model.body('table0').pos[:2])>half).any((2,3,4))
    violation = exit_table | (pos[..., 2]<.39).any((2,3))
    travel = pos[:, :, -1, 1]-history[-1, 6:9]
    dist = np.linalg.norm(travel[:, :, None]-TARGETS[:, None]*[1.,0.,0.], axis=-1)
    success = (dist < .05) & ~violation[..., None]
    return dict(seed=seed, profiles=profiles, order=order, history=history, state=state,
                trace=trace, contacts=np.array(contacts), violation=violation, effort=(trace[..., -1]**2).sum(2),
                distance=dist, success=success, **{'cal_'+k:v for k,v in L.stack(probes).items()})


def main():
    for split, seed, n in [('train',25100,96),('dev',25300,48)]:
        path = L.WORK/f'collision_{split}.npz'
        receipt = L.OUT/f'collision_{split}.json'
        if path.exists() or receipt.exists():
            raise FileExistsError(path)
        start = perf_counter()
        rows = []
        with ProcessPoolExecutor(max_workers=4) as jobs:
            for i, row in enumerate(jobs.map(family, range(seed,seed+n))):
                rows.append(row)
                if (i+1)%8==0:
                    print(split,i+1,round(perf_counter()-start,2),flush=True)
        data = L.stack(rows)
        assert all(np.isfinite(a).all() for a in data.values())
        with path.open('xb') as f:
            np.savez_compressed(f, **data)
        with receipt.open('x') as f:
            json.dump(dict(seed=seed,n=n,source=L.sha(__file__),launcher=L.sha(L.__file__),
                           protocol=L.sha(L.OUT/'collision.md'), bank=L.sha(path),
                           trials=n*(2*3*8+9*17), repeats=n*9, calibration=n*48,
                           contact=data['contacts'].mean((0,1,2)).tolist(),seconds=perf_counter()-start),
                      f, indent=2)


if __name__ == '__main__':
    main()
