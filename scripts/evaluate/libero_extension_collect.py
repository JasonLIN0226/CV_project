"""Load intervention on existing LIBERO Panda decision snapshots."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as score

OUT = f.ROOT / 'runs/libero_extension_20261214'
WORK = f.ROOT / 'build/libero_physical'
SCALE = 10.
IDX = (0, 1)


def collect(s, seed, mass, inertia):
    before, start = s.count, time.monotonic()
    original = score.load(seed, WORK / 'f1')
    x = WORK / f'rgb_saved/seed_{seed}.npz'
    rgb = json.loads((f.OUT / f'rgb_saved/seed_{seed}.json').read_text())
    record = f.OUT / f'families/seed_{seed}.json'
    if rgb['array_sha256'] != f.sha(x) or rgb['validation_sha256'] != f.sha(record):
        raise ValueError('Parent data changed')
    with np.load(x, allow_pickle=False) as z:
        s.model.body_pos[:] = z['body_pos']
        s.model.body_quat[:] = z['body_quat']
    s.model.body_mass[s.pid] = mass * SCALE
    s.model.body_inertia[s.pid] = inertia * SCALE
    s.mj.mj_setConst(s.model, s.data)
    siblings = []
    with np.load(WORK / f'f1/seed_{seed}.npz', allow_pickle=False) as z:
        anchor = z['anchor'], z['grip']
        for j in IDX:
            s.coefficients(f.MU[j])
            old = original['siblings'][j]
            if old['recent'] != original['siblings'][0]['recent']:
                raise ValueError('Different recent commands')
            decision = z[f'state_{j}'], z[f'drive_{j}']
            probes = [s.trial(anchor, [((.072, .0, h), 16, .7), ((.09, .268, h), 24, .95)], True)
                      for h in f.PROBES]
            choices = [s.trial(decision, f.plan(i)) for i in range(len(f.ACTIONS))]
            if choices[0] != s.trial(decision, f.plan(0)):
                raise ValueError('Decision replay')
            siblings.append(dict(mu=f.MU[j], recent=old['recent'], probes=probes, choices=choices, repeated_id=0))
    result = dict(seed=seed, mass=float(mass), inertia=inertia.tolist(), scale=SCALE, siblings=siblings,
                  source=f.sha(Path(__file__)), protocol=f.sha(OUT/'protocol.md'), original=f.sha(record),
                  transforms=f.sha(x), steps=s.count-before, elapsed=time.monotonic()-start,
                  versions=s.meta['versions'])
    with (OUT / f'families/seed_{seed}.json').open('x') as target:
        target.write(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    print(seed, s.count-before, round(result['elapsed'], 2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    (OUT/'families').mkdir(exist_ok=True)
    s = f.Session()
    try:
        s.start(13001)
        mass = s.model.body_mass[s.pid].copy()
        inertia = s.model.body_inertia[s.pid].copy()
        for seed in (*f.FIT, *f.VAL)[args.part::2]:
            if not (OUT / f'families/seed_{seed}.json').exists():
                collect(s, seed, mass, inertia)
    finally:
        s.env.close()


if __name__ == '__main__':
    main()
