"""Independent deployment tolerances around nominal catalog weights and friction."""
from scripts.evaluate import fetch_pairing as B
from scripts.evaluate.fetch_pairing import M,L,OUT,WORK,perf_counter,json,sys,ProcessPoolExecutor,np
from itertools import product
SPLITS={'manufacture':range(72500,72548),'recheck':range(73100,73164)}
STOCK=np.array(list(product([.04,.065,.11,.185],[.85,1.30,2.,3.10])))
def family(seed):
    rng=np.random.default_rng(seed+140633)
    e=M.env()
    prof=STOCK[None]*rng.uniform(.97,1.03,(2,16,2))
    cal=[]
    for k in range(2):
        state,h=M.fixture(e,seed,k)
        paths,force=zip(*(B.calibrate(e,k,state,h,p) for p in prof[k]))
        data=np.stack(paths)
        pos=data[:,:,3+3*k:6+3*k]
        delta=pos[:,-1]-h[-1,3+3*k:6+3*k]
        cal.append(dict(probe=data,probe_start=h,probe_impulse=np.stack(force),
                        probe_delta=delta,probe_exit=np.array([B.exits(e,z) for z in pos])))
    state,h=M.fixture(e,seed)
    flags=M.monitored(e)
    try:
        def play(i,j):
            M.set_physics(e,prof[[0,1],[i,j]])
            flags[:]=False
            trace,start=M.shot(e,state,.85)
            np.testing.assert_array_equal(start,h[-1])
            return dict(trace=trace,contact=flags.copy(),effort=(trace[:,-1]**2).sum(),
                        violation=B.exits(e,trace[:,3:9].reshape(-1,2,3)),delta=trace[-1,6:9]-start[6:9])
        rows=[[play(i,j) for j in range(16)] for i in range(16)]
        for i in rng.choice(16,2,replace=False):
            j=int(rng.integers(16))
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
            if len(rows)%4==0:
                print(split,len(rows),round(perf_counter()-t,2),flush=True)
    data=L.stack(rows)
    assert all(np.isfinite(v).all() for v in data.values())
    with dst.open('xb') as f:
        np.savez(f,**data)
    with receipt.open('x') as f:
        json.dump(dict(seeds=list(SPLITS[split]),time=perf_counter()-t,mujoco=M.mj.__version__,
                       n=len(rows),shots_per_fixture=256,repeats=2*len(rows),probes=32*len(rows),
                       contacts=data['contact'].mean((0,1,2)).tolist(),exits=int(data['violation'].sum()),
                       calibration_exits=int(data['probe_exit'].sum()),sha256=L.sha(dst),
                       protocol=L.sha(OUT/'grades.md'),source=L.sha(__file__),base=L.sha(M.__file__),
                       calibration=L.sha(B.__file__),launcher=L.sha(L.__file__)),f,indent=2)
if __name__=='__main__':
    for name in sys.argv[2:]:
        generate(name,int(sys.argv[1]))
