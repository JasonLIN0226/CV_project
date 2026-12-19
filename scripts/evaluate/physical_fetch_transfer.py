"""Change just the middle patch of the loaded-puck FetchSlide development fixture."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json
import numpy as np

from scripts.evaluate import physical_fetch_load as M

P, L = M.P, M.L
RANGES = {'in_range': (.03, .25), 'smooth': (.021, .029), 'rough': (.26, .40)}


def build(seed):
    e = L.env()
    M.load(e, 0.)
    e, row = P.setup(seed)
    base = row.pop('mu')[:3].repeat(3, axis=0)
    u = np.log(base[:, 1]/.03)/np.log(.25/.03)
    deltas = row['insert'] = np.tile(M.INSERT, 3)
    recent = row['history'][-1]
    result = {}
    for view, (low, high) in RANGES.items():
        mu = base.copy()
        if view != 'in_range':
            mu[:, 1] = low*(high/low)**u
        assert np.all((mu[:, 1]>=low) & (mu[:, 1]<=high))
        rows = []
        for i, (track, d) in enumerate(zip(mu, deltas)):
            M.restore(e, row['state'], recent, track, d)
            shots = []
            for speed in L.SPEEDS:
                P.track(e, recent[3], track)
                trial = L.shot(e, row['state'], speed)
                distance = np.linalg.norm(trial['end'][:3]-recent[3:]-M.GOALS, axis=1)
                trial.update(distance=distance, success=(distance<.05)&(not trial['violation']))
                shots.append(trial)
            idx = (seed+3*i)%16
            M.restore(e, row['state'], recent, track, d)
            repeat = L.shot(e, row['state'], L.SPEEDS[idx])
            np.testing.assert_array_equal(repeat['trace'], shots[idx]['trace'])
            rows.append(dict(recent=recent, **L.stack(shots)))
        result[view] = dict(**row, mu=mu, **L.stack(rows))
    return result


def main():
    seed, n = 24100, 48
    paths = {k:L.WORK/f'transfer_{k}.npz' for k in RANGES}
    out = L.OUT/'transfer_banks.json'
    if out.exists() or any(path.exists() for path in paths.values()):
        raise FileExistsError(out)
    start = perf_counter()
    data = []
    with ProcessPoolExecutor(max_workers=4) as jobs:
        for j, row in enumerate(jobs.map(build, range(seed, seed+n))):
            data.append(row)
            if (j+1)%4 == 0:
                print('families', j+1, 'elapsed', round(perf_counter()-start, 2), flush=True)
    for view, path in paths.items():
        bank = L.stack([r[view] for r in data])
        assert all(np.isfinite(v).all() for v in bank.values())
        with path.open('xb') as f:
            np.savez_compressed(f, **bank)
    hashes = [L.sha(p) for p in (__file__, M.__file__, P.__file__, L.__file__, L.OUT/'transfer.md')]
    with out.open('x') as f:
        json.dump(dict(first_seed=seed, n=n, trials=n*3*9*17, repeats=n*3*9, elapsed=perf_counter()-start,
                       sources=hashes, banks={v:L.sha(f) for v,f in paths.items()}, ranges=RANGES),
                  f, indent=2)


if __name__ == '__main__':
    main()
