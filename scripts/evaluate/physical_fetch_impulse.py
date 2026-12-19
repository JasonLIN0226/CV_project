"""Replay single-puck calibrations with a virtual instrument at the gripper."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json
import numpy as np

from scripts.evaluate import physical_fetch_collision as J
from scripts.aggregate_results import physical_fetch_collision as Q

L, mj = J.L, J.mj


def instrument(e):
    links = [e.model.body('robot0:'+n).id for n in ('gripper_link','l_gripper_finger_link','r_gripper_finger_link')]
    hand = set(np.flatnonzero(np.isin(e.model.geom_bodyid, links)))
    assert hand
    impulse = np.zeros(2)
    force = np.zeros(6)
    def advance(action):
        for _ in range(e.n_substeps):
            mj.mj_step(e.model, e.data)
            for j, (a,b) in enumerate(e.data.contact.geom):
                if (a in hand) != (b in hand):
                    mj.mj_contactForce(e.model,e.data,j,force)
                    impulse[0] += abs(force[0])*e.model.opt.timestep
                    fx = force[:3] @ e.data.contact[j].frame.reshape(3,3)[:, 0]
                    impulse[1] += (fx if a in hand else -fx)*e.model.opt.timestep
    e._mujoco_step = advance
    return impulse


def family(item):
    states, profiles, traces = item
    e = J.env()
    if not np.shape(e.goal)==(3,):
        e.reset(seed=24200)
    acc = instrument(e)
    out = np.zeros((2,3,8,2))
    for i in range(2):
        for j in range(3):
            p = np.array([[.1,2.],[.1,2.]])
            p[i] = profiles[i,j]
            J.set_physics(e,p)
            for k,sid in enumerate(J.SPEED_IDS):
                acc[:] = 0.
                trace, _ = J.shot(e, states[i], L.SPEEDS[sid])
                np.testing.assert_array_equal(trace,traces[i,j,k])
                out[i,j,k] = acc
    assert np.isfinite(out).all() and out[...,0].min()>=0
    return out


if __name__=='__main__':
    for split in ('train','dev'):
        file = L.WORK/f'impulse_{split}.npy'
        dest = L.OUT/f'impulse_{split}.json'
        if file.exists() or dest.exists():
            raise FileExistsError(dest)
        a = Q.read(split)
        then = perf_counter()
        items = zip(a['cal_state'],a['profiles'],a['cal_traces'])
        with ProcessPoolExecutor(max_workers=4) as pool:
            out = np.stack(list(pool.map(family, items)))
        with file.open('xb') as f:
            np.save(f, out)
        print(split, out.shape, np.quantile(out,[0,.05,.5,.95,1]),flush=True)
        with dest.open('x') as f:
            json.dump(dict(file=L.sha(file),source=L.sha(__file__),simulator=L.sha(J.__file__),
                           protocol=L.sha(L.OUT/'impulse.md'), n=out.size//2,seconds=perf_counter()-then),f,indent=2)
