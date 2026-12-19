"""Separate household reader replacement from calibrated training costs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import room_feedback as H
from scripts.train_scorer import room_exact_dp as D
from scripts.train_scorer.room_feedback_reprice import score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'out', 'save'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--index', type=int, choices=range(6), required=True)
    args = ap.parse_args()
    task, seed = ('open', 'switch')[args.index // 3], H.SEEDS[args.index % 3]
    stem = f'{task}-{seed}'
    old = args.out.parent / 'room_feedback_20261211'
    reference = json.loads((old / 'calibrated_cost' / f'{stem}.json').read_text())
    raw = json.loads((args.out.parent / 'room_exact_dp_20261212' / f'{stem}.json').read_text())
    dp_path = args.save.parent / 'room_exact_dp_20261212' / f'{stem}.pt'
    previous = torch.load(dp_path, map_location='cpu', weights_only=True)
    checkpoint = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != raw['checkpoint_sha256']:
        raise ValueError('Historical checkpoint mismatch')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    table = D.transitions(old / 'deployment.json')
    worlds = H.rooms(args.work, task)
    if set(worlds) != set(range(1, 17)) | set(range(21, 26)):
        raise ValueError('Room mismatch')
    reader = H.fit_reader(worlds, seed)
    reader.load_state_dict(weights['reader'])
    reader.eval()
    with torch.inference_mode():
        for world in worlds.values():
            world['read'] = reader(H.images(world['rgb'])).sigmoid().reshape(8, 6).numpy()
    db, val = [H.make_examples(worlds, split) for split in ('train', 'val')]
    raw_train, raw_val = H.sensors(worlds, db), H.sensors(worlds, val)
    cal_train, cal_val = H.sensors(worlds, db, 'cal'), H.sensors(worlds, val, 'cal')
    f, fv = H.frame_features(db, raw_train), H.frame_features(val, raw_val)
    goals = val['state'][np.arange(len(fv)), val['goal']]
    reset = val['route'] % 2
    metadata = dict(room=val['room'], route=val['route'], mask=val['mask'], site=val['goal'],
                    goals=goals, reset=reset)
    for key, data in metadata.items():
        np.testing.assert_array_equal(data, raw[key])
        if key in reference:
            np.testing.assert_array_equal(data, reference[key])
    for i in (1, 2):
        np.testing.assert_array_equal(f[::3], f[i::3])
    branches, x = D.graph(f[::3])
    D.check_tree(branches)
    costs = [torch.from_numpy(c.reshape(-1, 3, c.shape[1]).mean(1)) for c in H.tables(db, cal_train)]
    methods, receipts, fits, curves, paths = {}, {}, {}, {}, {}

    def evaluate(name, state=None, historical=False):
        model = D.selector(x.shape[-1], seed, state).eval() if state is not None else None
        mode = 'learned' if model is not None else 'coverage'
        path = H.roll(fv, np.random.default_rng(seed + 1), mode, model)[1]
        paths[name] = torch.tensor(np.stack(path), dtype=torch.int16)
        if historical:
            torch.testing.assert_close(paths[name], previous['paths'][name], atol=0, rtol=0)
        for output, values in [('rgb', raw_val), ('cal', cal_val)]:
            p, final, early, hit = score(val, values, path)
            after = np.array([table[(task, rm, start, site, cmd)] for rm, start, site, cmd
                              in zip(val['room'], reset, val['goal'], (p >= .5).astype(int))])
            metrics = dict(p=p, final=final, early=early, hit=hit, success=after == goals,
                           mixed=.5 * (early + final))
            key = f'{name}_{output}'
            methods[key] = {k: a.tolist() for k, a in metrics.items()}
            print(key, {k: round(float(a.mean()), 5) for k, a in metrics.items()})
            control = None
            if historical and output == 'rgb':
                control = raw['methods'][name]
            if output == 'cal' and name in ('coverage', 'terminal', 'dense'):
                control = reference['methods'][name if name == 'coverage' else name + '_old']
            if control is not None:
                errors = {k: float(np.max(np.abs(metrics[k].astype(float) - expected)))
                          for k, expected in control.items()}
                receipts[key] = errors
                if not all(v <= 1e-4 for v in errors.values()):
                    raise ValueError(f'Control mismatch {key} {errors}')

    evaluate('coverage', historical=True)
    for objective in ('terminal', 'dense'):
        evaluate(objective, weights['selectors'][objective], historical=True)
        for start in ('fresh', 'warm'):
            name = f'{start}_{objective}'
            evaluate(name, previous['fits'][name], historical=True)
    print('Verified original paths and calibrated controls', receipts)
    for objective in ('terminal', 'dense'):
        for start in ('fresh', 'warm'):
            name = f'repriced_{start}_{objective}'
            print(task, seed, name)
            model = D.selector(x.shape[-1], seed, weights['selectors'][objective] if start == 'warm' else None)
            curves[name] = D.train(model, x, branches, costs, seed, objective == 'dense')
            fits[name] = model.state_dict()
            evaluate(name, fits[name])
    result = dict(task=task, seed=seed, job=os.getenv('SLURM_JOB_ID'), control_max_errors=receipts,
                  checkpoint_sha256=raw['checkpoint_sha256'], original_dp_sha256=hashlib.sha256(dp_path.read_bytes()).hexdigest(),
                  curves=curves, methods=methods, **{k: a.tolist() for k, a in metadata.items()})
    args.save.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(paths=paths, fits=fits), args.save / f'{stem}.pt')
    dest = args.out / f'{stem}.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    temp.replace(dest)


if __name__ == '__main__':
    main()
