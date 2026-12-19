"""E4 contact density experiment, using fresh physical trials at disjoint amplitudes."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json
import numpy as np

from scripts.evaluate import physical_fetch_collision as M
from scripts.aggregate_results import physical_fetch_collision as J
L = M.L
OPTIONS = np.array([a for a in range(35,96) if a%5])


def family(args):
    seed, states, histories, profiles = args
    rng = np.random.default_rng(88719+int(seed))
    choices = np.stack([rng.choice(OPTIONS,40,replace=False) for _ in range(2)])
    order = rng.permutation(80)
    e = M.env()
    if np.shape(e.goal)!=(3,):
        e.reset(seed=24200)
    half = e.model.geom('table0').size[:2]
    data = np.empty((2,3,40,26,2))
    exits = np.zeros((2,3,40),bool)
    for i in (0,1):
        fields = [3+3*i,0]
        for j in range(3):
            p = np.array([[.1,2.],[.1,2.]])
            p[i] = profiles[i,j]
            M.set_physics(e,p)
            for k,a in enumerate(choices[i]):
                trace,start = M.shot(e,states[i],a/100)
                np.testing.assert_array_equal(start,histories[i,-1])
                data[i,j,k] = trace[:,fields]-start[fields]
                xyz = trace[:,3+3*i:6+3*i]
                exits[i,j,k] = (abs(xyz[:,:2]-e.model.body('table0').pos[:2])>half).any() or (xyz[:,2]<.39).any()
            k = int(seed+3*i+j)%40
            M.set_physics(e,p)
            rep, start = M.shot(e,states[i],choices[i,k]/100)
            np.testing.assert_array_equal(rep[:,fields]-start[fields],data[i,j,k])
    return dict(seed=seed,commands=choices,order=order,motion=data,violation=exits)


if __name__=='__main__':
    for split in ('train','dev'):
        b = J.read(split)
        path = L.WORK/f'length_{split}.npz'
        meta = L.OUT/f'length_{split}.json'
        if path.exists() or meta.exists():
            raise FileExistsError(path)
        then = perf_counter()
        rows = []
        args = zip(b['seed'],b['cal_state'],b['cal_history'],b['profiles'])
        with ProcessPoolExecutor(max_workers=4) as jobs:
            for i,row in enumerate(jobs.map(family,args)):
                rows.append(row)
                if (i+1)%8==0:
                    print(split,i+1,round(perf_counter()-then,2),flush=True)
        data = L.stack(rows)
        assert all(np.isfinite(v).all() for v in data.values())
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
        with meta.open('x') as f:
            json.dump(dict(path=L.sha(path),source=L.sha(__file__),simulator=L.sha(M.__file__),
                      protocol=L.sha(L.OUT/'length.md'),probes=len(rows)*240,repeats=len(rows)*6,
                      exits=int(data['violation'].sum()),seconds=perf_counter()-then),f,indent=2)
