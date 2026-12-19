"""Cross the same friction and mass interventions with two asymmetric insertions."""
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import gymnasium as gym
import numpy as np

from scripts.evaluate import physical_fetchpush_pose as P

L, OUT, WORK = P.L, P.OUT, P.WORK
ENV = None


def restore(e,row,i,sign):
    m = e.model
    body = m.body('object0')
    mass = row['mass'][i%3]
    shift = sign*.014
    m.body_sameframe[body.id] = 0
    body.ipos[:] = [0.,shift,0.]
    body.mass[0] = mass
    uniform = .05**2/6
    loaded = .30*uniform+.70*(.05**2+.01**2)/12+.30*.70*.02**2
    body.inertia[:] = mass*np.array([loaded,uniform,loaded])
    m.geom('object0').friction[0] = .1
    m.geom(m.body('table0').geomadr[0]).friction[0] = row['mu'][i//3]
    L.mj.mj_setConst(m,e.data)
    L.restore(e,row['state'])
    b = e.data.body('object0')
    np.testing.assert_allclose(b.xipos-b.xpos, b.xmat.reshape(3,3)[:,1]*shift,atol=1.e-14,rtol=0.)
    np.testing.assert_array_equal(e._get_obs()['observation'],row['history'][-1])


def fixture(row):
    global ENV
    if ENV is None:
        ENV = gym.make("FetchPush-v4").unwrapped
        ENV.reset(seed=0)
    e = ENV
    cases = []
    for i in range(9):
        for sign in [-1,1]:
            restore(e,row,i,sign)
            trials = [P.run_one(e,row,j) for j in range(16)]
            restore(e,row,i,sign)
            j = (int(row['seed'])+7*i+sign)%16
            repeat = P.run_one(e,row,j)
            for k in repeat:
                np.testing.assert_array_equal(trials[j][k],repeat[k])
            cases.append(L.stack(trials))
    return L.stack(cases)


def main():
    for split in ('dev','train'):
        dest, receipt = WORK/f'insert_{split}.npz',OUT/f'insert_{split}.json'
        if dest.exists() or receipt.exists():
            raise FileExistsError(split)
        anchor = WORK/f'{split}.npz'
        assert L.sha(anchor) == json.loads((OUT/f'{split}.json').read_text())['sha256']
        start = perf_counter()
        with np.load(anchor) as base:
            fields = {k:base[k] for k in ('state','history','sequence','seed','mu','mass')}
        rows = [{k:v[i] for k,v in fields.items()} for i in range(len(fields['seed']))]
        data = []
        with ProcessPoolExecutor(max_workers=6) as pool:
            for i, item in enumerate(pool.map(fixture,rows),1):
                data.append(item)
                if i%12 == 0:
                    print(split,i,round(perf_counter()-start,1),flush=True)
        x = dict(**fields,**L.stack(data))
        assert all(np.isfinite(v).all() for v in x.values())
        with dest.open('xb') as f:
            np.savez_compressed(f, **x)
        n = len(rows)
        with receipt.open('x') as f:
            json.dump(dict(sha256=L.sha(dest),anchor=L.sha(anchor),source=L.sha(__file__),
                           generator=L.sha(P.__file__), protocol=L.sha(OUT/'insert.md'), n=n,
                           trials=n*18*16, repeats=n*18, exits=int(x['violation'].sum()),
                           seconds=perf_counter()-start),f,indent=2)


if __name__ == '__main__':
    main()
