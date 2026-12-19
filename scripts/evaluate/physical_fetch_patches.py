"""Three-material FetchSlide development test with spatially varying table friction."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from scripts.evaluate import physical_fetch_launch as L
import numpy as np


def track(e,origin,coeff):
    boundary=origin+np.array([.155,.325])
    e.model.geom("object0").friction[0]=.02
    table=e.model.geom(e.model.body("table0").geomadr[0]).friction
    xpos=e.data.joint("object0:joint").qpos
    def advance(action):
        for _ in range(e.n_substeps):
            x=xpos[0]
            table[0]=coeff[0 if x<boundary[0] else 1 if x<boundary[1] else 2]
            L.mj.mj_step(e.model,e.data)
    e._mujoco_step=advance
    table[0]=coeff[0]


def setup(seed):
    e=L.env()
    if "_mujoco_step" in vars(e):
        del e._mujoco_step
    L.surface(e,.1)
    rng=np.random.default_rng(seed)
    initial=L.setup(e,seed,rng)
    coeff=np.exp(rng.uniform(np.log(.03),np.log(.25),(6,3)))
    order=rng.permutation(16)
    for _ in range(2):
        e.step(np.zeros(4))
    past=np.stack([e.step(np.zeros(4))[0]['observation'][:6] for _ in range(4)])
    return e,dict(initial=initial,history=past,state=L.snapshot(e),mu=coeff,sequence=order,seed=seed)


def family(seed):
    e,prepared=setup(seed)
    state=prepared["state"]
    cases=[]
    for k,mu in enumerate(prepared['mu']):
        track(e,prepared['history'][-1,3],mu)
        L.restore(e,state)
        recent=L.sensor(e)
        histories=[]
        for s in L.SPEEDS:
            track(e,recent[3],mu)
            histories.append(L.shot(e,state,s))
        idx=(seed+k)%16
        track(e,recent[3],mu)
        np.testing.assert_array_equal(L.shot(e,state,L.SPEEDS[idx])['trace'],histories[idx]['trace'])
        cases.append(dict(recent=recent,**L.stack(histories)))
    cases=L.stack(cases)
    assert np.all(cases['recent']==prepared['history'][-1])
    return dict(**prepared,**cases)


def main():
    for split,n,seed in [('train',96,19200),('dev',48,19400)]:
        path=L.WORK/f'patches_{split}.npz'
        meta=L.OUT/f'patches_{split}.json'
        if path.exists() or meta.exists():
            raise FileExistsError(path)
        start=time.time()
        cases=[]
        with ProcessPoolExecutor(max_workers=4) as jobs:
            for i,c in enumerate(jobs.map(family,range(seed,seed+n))):
                cases.append(c)
                if (i+1)%12==0:
                    print(split,i+1,round(time.time()-start,1),flush=True)
        bank=L.stack(cases)
        assert all(np.isfinite(x).all() for x in bank.values())
        with path.open('xb') as f:
            np.savez_compressed(f,**bank)
        s=bank['success']
        record=dict(seed=seed,n=n,source=L.sha(__file__),launcher=L.sha(L.__file__),
                    protocol=L.sha(L.OUT/'patches.md'),sha256=L.sha(path),split=split,
                    common=s.mean(1).max(1).mean(),ceiling=s.max(2).mean(),
                    shots=n*6*17,repeated=n*6,seconds=time.time()-start)
        with meta.open('x') as f:
            json.dump(record,f,indent=2,allow_nan=False)
        print(record,flush=True)


if __name__=='__main__':
    main()
