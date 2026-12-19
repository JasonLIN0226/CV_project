"""Match exact-DP household training with a full-prefix forecast target."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import room_exact_dp as D
from scripts.train_scorer import room_feedback as H
from scripts.train_scorer.room_feedback_reprice import score


def imitation_costs(db, values):
    queries = {k: db[k] for k in ('view', 'request', 'command')}
    stream, _ = H.streaming_site_forecasts(queries, values)
    targets = np.full(queries['request'].shape, np.nan, dtype=np.float64)
    for t in range(H.FIRST, H.T):
        slots = np.arange(t - H.R + 1)
        p = H.forecasts(queries, values, t, slots)
        np.testing.assert_allclose(p, stream[t], atol=2e-7, rtol=0.)
        targets[:, t] = np.where(queries['command'][:, t], p, 1. - p)
    costs = H.tables(dict(queries, outcome=targets), values)
    for t, c in enumerate(costs, H.FIRST):
        if not np.isfinite(c).all():
            raise ValueError('Invalid price or undefined target clock')
        # Complementing both probabilities for a negative command preserves squared error.
        pred = H.forecasts(queries, values, t, np.array([0, t - H.R]))
        pair = H.pair_idx(0, t - H.R)
        expected = np.mean((pred - stream[t])**2, axis=1)
        np.testing.assert_allclose(c[:, pair], expected, atol=5e-7, rtol=0.)
    return [torch.from_numpy(c.reshape(-1, 3, c.shape[1]).mean(1)) for c in costs]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'out', 'save'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--index', type=int, choices=range(6), required=True)
    ap.add_argument('--start', choices=('fresh', 'warm'), default='fresh')
    args = ap.parse_args()
    task, seed = ('open', 'switch')[args.index // 3], H.SEEDS[args.index % 3]
    stem = f'{task}-{seed}'
    reports, scratch = args.out.parents[1], args.save.parents[1]
    table = D.transitions(reports / 'room_feedback_20261211' / 'deployment.json')
    checkpoint = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    worlds = H.rooms(args.work, task)
    if set(worlds) != set(range(1, 17)) | set(range(21, 26)):
        raise ValueError(f'Room mismatch {list(worlds)}')
    # Reproduce the train-room calibration map, then use the archived RGB reader.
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
    for i in (1, 2):
        np.testing.assert_array_equal(f[::3], f[i::3])
        np.testing.assert_array_equal(fv[::3], fv[i::3])
    branches, x = D.graph(f[::3])
    D.check_tree(branches)
    goals = val['state'][np.arange(len(fv)), val['goal']]
    reset = val['route'] % 2
    metadata = dict(room=val['room'], route=val['route'], mask=val['mask'], site=val['goal'],
                    goals=goals, reset=reset)
    methods, checks, fits, paths, curves = {}, {}, {}, {}, {}

    def evaluate(model, values):
        path = H.roll(fv, np.random.default_rng(seed + 1), 'learned', model.eval())[1]
        p, final, early, hit = score(val, values, path)
        after = np.array([table[(task, rm, start, site, cmd)] for rm, start, site, cmd
                          in zip(val['room'], reset, val['goal'], (p >= .5).astype(int))])
        metrics = dict(p=p, final=final, early=early, hit=hit, success=after == goals,
                       mixed=.5 * (early + final))
        return torch.tensor(np.stack(path), dtype=torch.int16), metrics

    for prefix, study, train_values, val_values in (
            ('', 'room_exact_dp_20261212', raw_train, raw_val),
            ('cal_', 'room_exact_dp_calibrated_20261212', cal_train, cal_val)):
        source = json.loads((reports / study / f'{stem}.json').read_text())
        if (source['task'], source['seed'], source['checkpoint_sha256']) != (task, seed, digest):
            raise ValueError('Reader or seed mismatch')
        for k, a in metadata.items():
            np.testing.assert_array_equal(a, source[k])
        previous = torch.load(scratch / study / f'{stem}.pt', map_location='cpu', weights_only=True)
        costs = imitation_costs(db, train_values)
        for objective in ('terminal', 'dense'):
            prior = ('repriced_' if prefix else '') + args.start + '_' + objective
            key = prior + ('_cal' if prefix else '')
            model = D.selector(x.shape[-1], seed, previous['fits'][prior])
            path, metrics = evaluate(model, val_values)
            torch.testing.assert_close(path, previous['paths'][prior], atol=0, rtol=0)
            ref = source['methods'][key]
            np.testing.assert_array_equal(metrics['success'], ref['success'])
            checks[key] = max(float(np.max(np.abs(a.astype(float) - ref[k])))
                              for k, a in metrics.items())
            if not checks[key] <= 1e-4:
                raise ValueError(f'Control mismatch {key} {checks[key]}')
            name = prefix + 'imitation_' + objective
            print(task, seed, name, 'matched observed-target paths', checks[key])
            start = weights['selectors'][objective] if args.start == 'warm' else None
            model = D.selector(x.shape[-1], seed, start)
            curves[name] = D.train(model, x, branches, costs, seed, objective == 'dense')
            paths[name], metrics = evaluate(model, val_values)
            methods[name] = {k: a.tolist() for k, a in metrics.items()}
            fits[name] = model.state_dict()
            print(name, {k: round(float(a.mean()), 5) for k, a in metrics.items()})

    result = dict(task=task, seed=seed, job=os.getenv('SLURM_JOB_ID'), control_max_errors=checks,
                  checkpoint_sha256=digest, curves=curves, methods=methods, start=args.start,
                  **{k: a.tolist() for k, a in metadata.items()})
    args.save.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(paths=paths, fits=fits), args.save / f'{stem}.pt')
    dest = args.out / f'{stem}.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    tmp.replace(dest)


if __name__ == '__main__':
    main()
