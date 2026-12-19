"""Restore the same FetchPush cube state and execute 16 directional interventions."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np

from scripts.evaluate import physical_fetch_launch as L

OUT = L.ROOT/'runs/physical_fetchpush_20261214'
WORK = L.ROOT/'build/fetchpush'
MENU = list(product((.25, .45, .70, 1.), (-.24, -.08, .08, .24)))
YAW = np.arange(-30, 31, 15)
DIST = np.arange(60, 181, 30)*.001
ENV = None


def prepare(seed):
    global ENV
    if ENV is None:
        ENV = gym.make("FetchPush-v4").unwrapped
    e = ENV
    model = e.model
    cube = model.body('object0')
    floor = model.geom(model.body('table0').geomadr[0])
    cube.mass[0] = 2.
    cube.inertia[:] = 2.*.05**2/6
    floor.friction[0] = model.geom('object0').friction[0] = 1.
    L.mj.mj_setConst(model, e.data)
    e.reset(seed=seed)
    q = e.data.joint("object0:joint")
    rng = np.random.default_rng(seed)
    origin = e.initial_gripper_xpos[:2]+[-.095,0]+rng.uniform(-.002,.002,2)
    q.qpos[:] = [*origin,.425,1,0,0,0]
    q.qvel[:] = 0
    L.mj.mj_forward(model,e.data)
    history = np.array([e.step(np.zeros(4))[0]['observation'] for i in range(6)])[2:]
    mu = np.exp(rng.uniform(*np.log([.16,.95]),3))
    mass = np.exp(rng.uniform(*np.log([1.,3.]),3))
    return e, dict(state=L.snapshot(e),history=history,seed=seed,mu=mu,mass=mass,sequence=rng.permutation(16))


def set_case(e, row, i):
    cube = e.model.body('object0')
    cube.mass[0] = row['mass'][i%3]
    cube.inertia[:] = cube.mass[0]*.05**2/6
    e.model.geom('object0').friction[0] = .1
    e.model.geom(e.model.body('table0').geomadr[0]).friction[0] = row['mu'][i//3]
    L.mj.mj_setConst(e.model,e.data)
    L.restore(e,row['state'])
    np.testing.assert_array_equal(e._get_obs()['observation'],row['history'][-1])


def run_one(e,row,j):
    L.restore(e,row['state'])
    v,r = MENU[j]
    pos, rot, control = [], [], []
    for t in range(22):
        a = np.clip(4.-v*t,0.,v)
        cmd = np.array([-a,r*a,0.,0.])
        xyz = e.step(cmd)[0]['observation'][3:6]
        pos.append(xyz)
        rot.append(e.data.body('object0').xmat.copy().reshape(3,3))
        control.append(cmd[:2].copy())
    pos, rot = np.asarray(pos),np.asarray(rot)
    table = e.model.body('table0')
    half = e.model.geom(table.geomadr[0]).size[:2]
    violation = np.any(abs(pos[:,:2]-table.pos[:2]) > half) or np.any(pos[:,2]<.39)
    delta = pos[-1]-row['history'][-1,3:6]
    yaw = np.rad2deg(np.arctan2(rot[-1,1,0], rot[-1,0,0]))
    tilt = np.rad2deg(np.arccos(np.clip(rot[-1,2,2],-1.,1.)))
    orientation = np.abs((yaw-YAW+180)%360-180)
    distance = np.linalg.norm(delta+[.1,0.,0.])
    distances = np.linalg.norm(delta+DIST[:,None]*[1.,0.,0.],axis=1)
    rotate = (orientation <= 10) & (tilt <= 10) & (not violation)
    return dict(xyz=pos, axes=rot, action=np.array(control), effort=np.square(control).sum(),
                violation=violation, tilt=tilt, yaw=yaw, yaw_error=orientation, delta=delta,
                distance=distance, distances=distances, rotate=rotate, pose=rotate & (distance<.05),
                translate=(distances<.05) & (not violation))


def fixture(seed):
    e, row = prepare(seed)
    cases = []
    for i in range(9):
        set_case(e,row,i)
        trials = [run_one(e,row,j) for j in range(16)]
        set_case(e,row,i)
        j = (seed+5*i)%16
        again = run_one(e,row,j)
        for k in trials[j]:
            np.testing.assert_array_equal(trials[j][k], again[k])
        cases.append(L.stack(trials))
    return dict(**row,**L.stack(cases))


def main():
    for split, start, n in [('train',40500,96),('dev',40600,48)]:
        dest, receipt = WORK/f'{split}.npz',OUT/f'{split}.json'
        if dest.exists() or receipt.exists():
            raise FileExistsError(split)
        begin = time.perf_counter()
        data = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i, c in enumerate(pool.map(fixture, range(start,start+n)),1):
                data.append(c)
                if i%12 == 0:
                    print(split, i, time.perf_counter()-begin, flush=True)
        x = L.stack(data)
        assert all(np.isfinite(v).all() for v in x.values())
        with dest.open('xb') as f:
            np.savez_compressed(f,**x)
        with receipt.open('x') as f:
            json.dump(dict(sha256=L.sha(dest), source=L.sha(__file__), restore=L.sha(L.__file__),
                           protocol=L.sha(OUT/'protocol.md'), seeds=x['seed'].tolist(), n=n,
                           trials=n*9*16, replays=n*9, seconds=time.perf_counter()-begin,
                           menu=MENU, exits=int(x['violation'].sum())),f,indent=2)


if __name__=='__main__':
    main()
