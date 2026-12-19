"""E4, skew the boundary between the two unmarked sliding materials."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next as E

L, BUILD, OUT = E.L,E.BUILD,E.OUT


def slope(seed):
    return np.random.default_rng(920000+int(seed)).choice([-.1,.1])


def shot(e, state, start, coeff, seam, action):
    e.model.geom('object0').friction[0] = .02
    table = e.model.geom(e.model.body('table0').geomadr[0]).friction
    xy = e.data.joint('object0:joint').qpos[:2]
    edge,far,pivot,divider = start[3]+.095,start[3]+.290,start[3]+.250,start[4]
    def apply(action):
        for _ in range(e.n_substeps):
            table[0] = .09 if xy[0]<edge else coeff[int(xy[1]>=divider+seam*(xy[0]-pivot)),int(xy[0]>=far)]
            L.mj.mj_step(e.model,e.data)
    e._mujoco_step = apply
    table[0] = .09
    L.restore(e,state)
    np.testing.assert_array_equal(L.sensor(e),start)
    trace = []
    for dx,dy in action:
        obs = e.step(np.array([dx,dy,0.,0.]))[0]['observation']
        trace.append([*obs[:6],*obs[11:14]])
    return np.array(trace)


def family(src):
    e = L.env()
    e.reset(seed=0)
    seed = int(src['seed'])
    seam = slope(seed)
    motion = np.concatenate((E.commands(E.DELIVERY),E.commands(E.PROBES)[src['ids']]))
    traces = []
    for j,coeff in enumerate(src['fields']):
        def perform(act):
            return shot(e, src['state'], src['history'][-1], coeff, seam, act)
        trace = np.stack([perform(act) for act in motion])
        k = (seed+j)%16
        np.testing.assert_array_equal(trace[k],perform(motion[k]))
        np.testing.assert_array_equal(trace[:,:4],src['traces'][j,:,:4])
        traces.append(trace)
    return np.asarray(traces)


def load(split):
    path = BUILD/f'diagonal_{split}.npz'
    record = json.loads((OUT/f'diagonal_{split}.json').read_text())
    assert L.sha(path)==record['data'] and L.sha(__file__)==record['source']
    assert record['plan']==L.sha(OUT/'diagonal.md') and record['previous']==L.sha(OUT/(split+'.json'))
    bank = E.load(split)
    with np.load(path) as f:
        np.testing.assert_array_equal(bank['seed'],f['seed'])
        np.testing.assert_array_equal(bank['traces'][:,:,:,:4],f['traces'][:,:,:,:4])
        bank['traces'] = f['traces']
    return bank


def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        for split in E.SPLITS:
            start = perf_counter()
            bank = E.load(split)
            n = len(bank['seed'])
            cases = [{k:v[i] for k,v in bank.items()} for i in range(n)]
            output = []
            for i,tr in enumerate(pool.map(family,cases),1):
                output.append(tr)
                if i%8==0:
                    print(split,i,round(perf_counter()-start,2),flush=True)
            values = np.array(output)
            assert np.isfinite(values).all()
            path = BUILD/f'diagonal_{split}.npz'
            with path.open('xb') as f:
                np.savez_compressed(f,traces=values,seed=bank['seed'])
            record = dict(source=L.sha(__file__),plan=L.sha(OUT/'diagonal.md'),data=L.sha(path),
                          previous=L.sha(OUT/(split+'.json')),slopes=[float(slope(i)) for i in bank['seed']],
                          launches=n*9*(values.shape[2]+1),seconds=perf_counter()-start)
            with (OUT/f'diagonal_{split}.json').open('x') as f:
                json.dump(record,f,indent=2)


if __name__=='__main__':
    main()
