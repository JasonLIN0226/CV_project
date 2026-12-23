"""Matched development launch bank in Gymnasium Robotics FetchSlide."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import gymnasium as gym
import gymnasium_robotics as gr
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/physical_fetch_20261213'
WORK = ROOT/'build/fetch_qualification'
GOALS = np.arange(240, 481, 60)/1000.
FRICTION = np.array([.04,.065,.09,.12,.16,.20])
SPEEDS = np.arange(5,21)/20.
STATE = mj.mjtState.mjSTATE_INTEGRATION
ENV = None


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def env():
    global ENV
    if ENV is None:
        ENV = gym.make("FetchSlide-v4").unwrapped
    return ENV


def snapshot(e):
    x = np.zeros(mj.mj_stateSize(e.model, STATE))
    mj.mj_getState(e.model,e.data,x,STATE)
    return x


def restore(e,x):
    mj.mj_setState(e.model,e.data,x,STATE)
    mj.mj_forward(e.model,e.data)


def sensor(e):
    return e._get_obs()['observation'][:6].copy()


def setup(e,seed,rng):
    e.reset(seed=seed)
    x,y,_ = e.initial_gripper_xpos
    q = e.data.joint("object0:joint")
    q.qpos[:] = [x+.095+rng.uniform(-.002,.002),y+rng.uniform(-.001,.001),.420,1,0,0,0]
    q.qvel[:] = 0
    mj.mj_forward(e.model,e.data)
    return snapshot(e)


def surface(e,mu):
    e.model.geom('object0').friction[0] = mu
    e.model.geom(e.model.body('table0').geomadr[0]).friction[0] = mu


def shot(e, state, speed, feedback=None):
    restore(e,state)
    origin = sensor(e)[3:]
    trace = []
    effort = 0.
    for i in range(26):
        a = speed if (i+1)*speed <= 4.45+1e-12 else 0.
        if feedback is not None:
            a = feedback(i,trace,a)
        act = np.array([a,0,0,0])
        obs=e.step(act)[0]['observation']
        trace.append([*obs[:6],*obs[11:14],a])
        effort += np.dot(act,act)
    out=np.asarray(trace)
    pos=out[:,3:6]
    m=e.model
    table=m.body('table0')
    half=m.geom(table.geomadr[0]).size[:2]
    fail = bool(np.any(abs(pos[:,:2]-table.pos[:2])>half) or np.any(pos[:,2]<.39))
    final = pos[-1]
    dist=np.linalg.norm(final-origin-GOALS[:,None]*[1.,0.,0.],axis=1)
    return dict(trace=out, distance=dist, success=(dist<e.distance_threshold)&(not fail),
                effort=effort, violation=fail, end=out[-1,3:9], dx=final[0]-origin[0])


def stack(items):
    return {key:np.stack([row[key] for row in items]) for key in items[0]}


def family(seed):
    e=env()
    rng=np.random.default_rng(seed)
    surface(e,.1)
    init=setup(e,seed,rng)
    mu=FRICTION*rng.uniform(.97,1.03,len(FRICTION))
    sequence=rng.permutation(16)
    # Reseat on the common fixture. Change surface only for the release from rest.
    for _ in range(2):
        e.step(np.zeros(4))
    history=np.stack([e.step(np.zeros(4))[0]["observation"][:6] for _ in range(4)])
    state=snapshot(e)
    rows=[]
    for k,coeff in enumerate(mu):
        surface(e,coeff)
        restore(e,state)
        recent=sensor(e)
        candidates=[shot(e,state,s) for s in SPEEDS]
        repeat=(seed+k)%16
        np.testing.assert_array_equal(shot(e,state,SPEEDS[repeat])['trace'],candidates[repeat]['trace'])
        rows.append(dict(**stack(candidates),recent=recent))
    result=stack(rows)
    assert np.all(result['recent']==result['recent'][0])
    return dict(**result,history=history,initial=init,state=state,mu=mu,sequence=sequence,seed=seed)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['pilot','train','dev'],required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    n,base={'pilot':(2,17200),'train':(96,17300),'dev':(48,17500)}[args.split]
    path=WORK/(args.split+'.npz')
    meta=OUT/(args.split+'.json')
    if path.exists() or meta.exists():
        raise FileExistsError(path)
    start=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        tasks=executor.map(family,range(base,base+n))
        data=[]
        for i,row in enumerate(tasks):
            data.append(row)
            if (i+1)%12==0:
                print(args.split,i+1,round(time.time()-start,2),flush=True)
    data=stack(data)
    assert all(np.isfinite(a).all() for a in data.values())
    success=data["success"]
    common=success.mean(1).max(1)
    ceiling=success.max(2).mean(1)
    WORK.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        np.savez_compressed(f,**data)
    summary=dict(split=args.split,first_seed=base,n=n,seconds=time.time()-start,simulator='FetchSlide-v4',
                 versions=[gym.__version__,gr.__version__,mj.__version__,np.__version__],
                 sha256=sha(path),script=sha(__file__),protocol=sha(OUT/'protocol.md'),
                 common=common.mean(),ceiling=ceiling.mean(),any_violation=float(data['violation'].mean()),
                 launch_controls=26,shots=n*6*17,repeated=n*6,matched_recent=n,
                 goals=GOALS.tolist(),speeds=SPEEDS.tolist(),family_gain=(ceiling-common).mean(1).tolist())
    if args.split!='pilot':
        with meta.open('x') as f:
            json.dump(summary,f,indent=2,allow_nan=False)
    print(args.split,summary['common'],summary['ceiling'],summary['any_violation'])


if __name__=='__main__':
    main()
