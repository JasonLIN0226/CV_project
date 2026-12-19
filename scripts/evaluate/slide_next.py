"""Collect matched counterfactual FetchSlide fixtures with two spatially split tracks."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next_pilot as Pilot

L, P = Pilot.L, Pilot.P
OUT, BUILD = Pilot.OUT, Pilot.BUILD
DELIVERY = np.array([.37,.47,.54,.62,.72,.80,.89,.99])
PROBES = np.array([.26,.34,.43,.51,.65,.76,.85,.94])
TARGETS = np.array([[d, side, 0] for d in (230,300,370,440) for side in (-40,40)])/1000
TICKS = 26
SPLITS = {'train': (74100,48), 'dev': (74300,32)}


def commands(menu):
    return np.stack([Pilot.command(v, steer) for steer in (-.05,.05) for v in menu])


def surfaces(seed):
    rng = np.random.default_rng(seed+1_000_000)
    near = rng.uniform([.03,.08,.16],[.06,.13,.23],(2,3))
    far = np.exp(rng.uniform(np.log(.03),np.log(.23),(2,3)))
    fields = np.stack((near,far),axis=-1)
    return np.array([[fields[0,i],fields[1,j]] for i in range(3) for j in range(3)])


def set_track(e, center, coeff):
    e.model.geom('object0').friction[0] = .02
    table = e.model.geom(e.model.body('table0').geomadr[0]).friction
    xy = e.data.joint('object0:joint').qpos[:2]
    edge, far, divider = center[0]+.095, center[0]+.290, center[1]
    def apply(action):
        for _ in range(e.n_substeps):
            table[0] = .09 if xy[0] < edge else coeff[int(xy[1]>=divider),int(xy[0]>=far)]
            L.mj.mj_step(e.model,e.data)
    e._mujoco_step = apply
    table[0] = .09


def shot(e, state, recent, coeff, action):
    set_track(e,recent[3:5],coeff)
    L.restore(e,state)
    np.testing.assert_array_equal(L.sensor(e),recent)
    trace = []
    for dx,dy in action:
        obs = e.step(np.array([dx,dy,0.,0.]))[0]['observation']
        trace.append([*obs[:6],*obs[11:14]])
    return np.array(trace)


def family(seed):
    e,row = P.setup(seed)
    obs = row['history'][-1]
    ids = row['sequence'][:16 if seed<74300 else 8]
    motion = np.concatenate((commands(DELIVERY),commands(PROBES)[ids]))
    fields = surfaces(seed)
    traces = []
    for i,coeff in enumerate(fields):
        trace = np.stack([shot(e,row['state'],obs,coeff,act) for act in motion])
        repeat = (seed+i)%16
        np.testing.assert_array_equal(trace[repeat],shot(e,row['state'],obs,coeff,motion[repeat]))
        traces.append(trace)
    traces = np.array(traces)
    assert np.all(traces[:,:,:4] == traces[:1,:,:4])
    body = e.model.body('table0')
    return dict(seed=seed, ids=ids, fields=fields, traces=traces, state=row['state'], history=row['history'],
                table=body.pos.copy(), half=e.model.geom(body.geomadr[0]).size[:2].copy())


def load(split):
    file = BUILD/(split+'.npz')
    record = json.loads((OUT/(split+'.json')).read_text())
    assert record['data']==L.sha(file)
    assert all(L.sha(L.ROOT/k)==v for k,v in record['sources'].items())
    data = dict(np.load(file))
    np.testing.assert_array_equal(data['seed'],record['seeds'])
    return data


def main():
    files = (Path(__file__),Path(Pilot.__file__),Path(L.__file__),Path(P.__file__),OUT/'protocol.md')
    with ProcessPoolExecutor(max_workers=2) as pool:
        for split,(base,n) in SPLITS.items():
            start = perf_counter()
            seeds = list(range(base,base+n))
            rows = []
            for i,r in enumerate(pool.map(family,seeds),1):
                rows.append(r)
                if i%4==0:
                    print(split,i,round(perf_counter()-start,2),flush=True)
            values = L.stack(rows)
            assert all(np.all(np.isfinite(v)) for v in values.values())
            path = BUILD/(split+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,**values)
            record = dict(seeds=seeds, sources={str(p.relative_to(L.ROOT)):L.sha(p) for p in files},
                          data=L.sha(path), probes=n*9*len(rows[0]['ids']), deliveries=n*9*16, repeats=n*9,
                          duration=perf_counter()-start, numpy=np.__version__, mujoco=L.mj.__version__)
            with (OUT/(split+'.json')).open('x') as f:
                json.dump(record,f,indent=2)


if __name__=='__main__':
    main()
