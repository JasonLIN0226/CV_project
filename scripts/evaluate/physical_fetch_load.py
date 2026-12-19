"""Physically matched mass-distribution and surface changes on FetchSlide."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json
import numpy as np

from scripts.evaluate import physical_fetch_patches as P

L = P.L
INSERT = np.array([-.016, 0., .016])
GOALS = np.array([[v, y, 0.] for v in L.GOALS for y in (-.035, 0., .035)])


def load(e, offset):
    model = e.model
    body = model.body("object0")
    assert body.mass[0] == 2
    radius, half_height = model.geom("object0").size[:2]
    assert abs(offset)+.008 <= radius
    xy = (radius**2+.008**2)/4+2*half_height**2/3
    z = (radius**2+.008**2)/2
    model.body_sameframe[body.id] = 0
    body.ipos[:] = [0., offset/2, 0.]
    body.inertia[:] = [xy+offset**2/2, xy, z+offset**2/2]
    L.mj.mj_setConst(model, e.data)


def restore(e, state, recent, mu, delta):
    load(e, delta)
    P.track(e, recent[3], mu)
    L.restore(e, state)
    np.testing.assert_array_equal(L.sensor(e), recent)
    b = e.data.body("object0")
    np.testing.assert_allclose(b.xipos-b.xpos, b.xmat.reshape(3, 3)[:, 1]*(delta/2), atol=1.e-13, rtol=0.)


def family(seed):
    e = L.env()
    load(e, 0.)
    e, row = P.setup(seed)
    mu = row['mu'] = row['mu'][:3].repeat(3, axis=0)
    offsets = row['insert'] = np.tile(INSERT, 3)
    recent = row['history'][-1]
    cases = []
    for i, (track, delta) in enumerate(zip(mu, offsets)):
        restore(e, row['state'], recent, track, delta)
        shots = []
        for speed in L.SPEEDS:
            P.track(e, recent[3], track)
            sample = L.shot(e, row['state'], speed)
            d = np.linalg.norm(sample['end'][:3]-recent[3:]-GOALS, axis=1)
            sample.update(distance=d, success=(d<.05)&(not sample['violation']))
            shots.append(sample)
        j = (seed+3*i)%16
        restore(e, row['state'], recent, track, delta)
        rep = L.shot(e, row['state'], L.SPEEDS[j])
        np.testing.assert_array_equal(rep['trace'], shots[j]['trace'])
        cases.append(dict(recent=recent, **L.stack(shots)))
    return dict(**row, **L.stack(cases))


if __name__ == '__main__':
    for split, n, seed in [('train', 96, 23100), ('dev', 48, 23300)]:
        path = L.WORK/f'load_{split}.npz'
        meta = L.OUT/f'load_{split}.json'
        if path.exists() or meta.exists():
            raise FileExistsError(path)
        start = perf_counter()
        data = []
        with ProcessPoolExecutor(max_workers=4) as jobs:
            for i, c in enumerate(jobs.map(family, range(seed, seed+n))):
                data.append(c)
                if (i+1)%12 == 0:
                    print(split, i+1, round(perf_counter()-start, 1), flush=True)
        bank = L.stack(data)
        assert all(np.isfinite(v).all() for v in bank.values())
        with path.open('xb') as f:
            np.savez_compressed(f, **bank)
        hashes = [L.sha(path), L.sha(__file__), L.sha(P.__file__), L.sha(L.__file__), L.sha(L.OUT/'load.md')]
        with meta.open('x') as f:
            json.dump(dict(split=split, n=n, seed=seed, hashes=hashes, goals=GOALS.tolist(),
                           shots=n*9*17, repeats=n*9, elapsed=perf_counter()-start), f, indent=2)
