"""Physical delivery by two interacting parts, after single-part identification."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import sys
import numpy as np
from scripts.evaluate import physical_fetch_collision as M
L,mj = M.L,M.mj
WORK=L.ROOT/'build/fetch_pairing'
OUT=L.ROOT/'runs/fetch_pairing_20261214'
SPLITS={'train':range(71200,71328),'dev':range(71600,71664)}
BASE = np.array([[.1,2.],[.1,2.]])
def calibrate(e,k,state,h,profile):
    pars=BASE.copy()
    pars[k]=profile
    M.set_physics(e,pars)
    g=e.puck_geom[k]
    impulse=np.zeros(3)
    force=np.zeros(6)
    floor=e.model.geom('table0').id
    def step(action):
        for _ in range(e.n_substeps):
            mj.mj_step(e.model,e.data)
            for j,(a,b) in enumerate(e.data.contact.geom):
                if g in (a,b) and floor not in (a,b):
                    mj.mj_contactForce(e.model,e.data,j,force)
                    impulse[:] += (1 if g==b else -1)*e.model.opt.timestep*(force[:3]@e.data.contact[j].frame.reshape(3,3))
    e._mujoco_step=step
    try:
        trace,start=M.shot(e,state,.65)
    finally:
        del e._mujoco_step
    np.testing.assert_array_equal(start,h[-1])
    return trace,impulse
def exits(e,xyz):
    return ((abs(xyz[...,:2]-e.model.body('table0').pos[:2]) > e.model.geom('table0').size[:2]).any() or (xyz[...,2]<.39).any())
def family(seed):
    rng=np.random.default_rng(seed+140633)
    e=M.env()
    prof=np.exp(rng.uniform(np.log([.032,.75]),np.log([.22,3.5]),(2,8,2)))
    cal=[]
    for k in range(2):
        state,h=M.fixture(e,seed,k)
        paths,force=zip(*(calibrate(e,k,state,h,p) for p in prof[k]))
        data=np.stack(paths)
        pos=data[:,:,3+3*k:6+3*k]
        delta=pos[:,-1]-h[-1,3+3*k:6+3*k]
        cal.append(dict(probe=data,probe_start=h,probe_impulse=np.stack(force),
                        probe_delta=delta,probe_exit=np.array([exits(e,z) for z in pos])))
    state,h=M.fixture(e,seed)
    flags=M.monitored(e)
    try:
        def play(i,j):
            M.set_physics(e,prof[[0,1],[i,j]])
            flags[:]=False
            trace,start=M.shot(e,state,.85)
            np.testing.assert_array_equal(start,h[-1])
            return dict(trace=trace,contact=flags.copy(),effort=(trace[:,-1]**2).sum(),
                        violation=exits(e,trace[:,3:9].reshape(-1,2,3)),delta=trace[-1,6:9]-start[6:9])
        rows=[[play(i,j) for j in range(8)] for i in range(8)]
        i,j=rng.integers(8,size=2)
        repeat=play(i,j)
        for k,v in repeat.items():
            np.testing.assert_array_equal(v,rows[i][j][k])
    finally:
        del e._mujoco_step
    return dict(seed=seed,profiles=prof,history=h,state=state,**L.stack(cal),**L.stack([L.stack(r) for r in rows]))
def generate(split,workers):
    dst=WORK/(split+'.npz')
    receipt=OUT/(split+'.json')
    if dst.exists() or receipt.exists():
        raise FileExistsError(split)
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[]
        for row in pool.map(family,SPLITS[split]):
            rows.append(row)
            if len(rows)%8==0:
                print(split,len(rows),round(perf_counter()-t,2),flush=True)
    data=L.stack(rows)
    assert all(np.isfinite(v).all() for v in data.values())
    with dst.open('xb') as f:
        np.savez(f,**data)
    with receipt.open('x') as f:
        json.dump(dict(seeds=list(SPLITS[split]),time=perf_counter()-t,mujoco=mj.__version__,
                       n=len(rows),shots_per_fixture=64, repeats=len(rows),probes=16*len(rows),
                       contacts=data['contact'].mean((0,1,2)).tolist(),exits=int(data['violation'].sum()),
                       calibration_exits=int(data['probe_exit'].sum()),sha256=L.sha(dst),
                       protocol=L.sha(OUT/'protocol.md'),source=L.sha(__file__),base=L.sha(M.__file__),
                       launcher=L.sha(L.__file__)),f,indent=2)
if __name__=='__main__':
    for name in sys.argv[2:]:
        generate(name,int(sys.argv[1]))
