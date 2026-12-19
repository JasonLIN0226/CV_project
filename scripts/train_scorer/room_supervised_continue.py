"""Warm-started exact risk versus continued CE at the same selector compute."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import room_exact_dp as D
from scripts.train_scorer import room_feedback as H
from scripts.train_scorer.room_feedback_reprice import score

BATCH = 64 * 165
BUDGET = 360 * BATCH


def order(n, seed):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(12):
        torch.randperm(n, generator=gen)
    return torch.cat([torch.randperm(n, generator=gen) for _ in range(-(-BUDGET // n))])[:BUDGET]


def supervised(model, x, y, permutation, batch):
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    curve = []
    for ix in permutation.split(batch):
        loss = -(y[ix] * model(x[ix]).log_softmax(-1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        if batch == BATCH:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        curve.append(loss.item())
    return curve


def measured(model, fn, *args):
    record = dict(pools=0, mac=0, updates=0)

    def count(layer, inputs, output):
        n = output.numel() // layer.out_features
        record['mac'] += n * layer.in_features * layer.out_features * (2 + int(inputs[0].requires_grad))
        if layer is model.phi[0]:
            record['pools'] += n // 3
            record['updates'] += 1

    hooks = [layer.register_forward_hook(count) for layer in model.modules()
             if isinstance(layer, torch.nn.Linear)]
    start = time.perf_counter()
    try:
        curve = fn(model, *args)
    finally:
        for hook in hooks:
            hook.remove()
    record['seconds'] = time.perf_counter() - start
    if record['pools'] != BUDGET or not np.isfinite(curve).all():
        raise ValueError(f'Invalid training run {record}')
    return record, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'out', 'save'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--index', type=int, choices=range(6), required=True)
    args = ap.parse_args()
    task, seed = ('open', 'switch')[args.index // 3], H.SEEDS[args.index % 3]
    stem = f'{task}-{seed}'
    reference = json.loads((args.out.parent / 'room_exact_dp_20261212' / (stem + '.json')).read_text())
    table = D.transitions(args.out.parent / 'room_feedback_20261211/deployment.json')
    checkpoint = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != reference['checkpoint_sha256']:
        raise ValueError('Archived reader or selector changed')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    worlds = H.rooms(args.work, task)
    if set(worlds) != set(range(1, 17)) | set(range(21, 26)):
        raise ValueError('Incorrect train or development rooms')
    reader = H.SiteReader()
    reader.load_state_dict(weights['reader'])
    reader.eval()
    with torch.inference_mode():
        for w in worlds.values():
            w['read'] = reader(H.images(w['rgb'])).sigmoid().reshape(8, 6).numpy()
    db, val = [H.make_examples(worlds, split) for split in ('train', 'val')]
    v, vv = H.sensors(worlds, db), H.sensors(worlds, val)
    f, fv = H.frame_features(db, v), H.frame_features(val, vv)
    for i in (1, 2):
        np.testing.assert_array_equal(f[::3], f[i::3])
    branches, x = D.graph(f[::3])
    D.check_tree(branches)
    raw = H.tables(db, v)
    prices = [torch.from_numpy(c.reshape(-1, 3, c.shape[1]).mean(1)) for c in raw]
    goals = val['state'][np.arange(len(vv)), val['goal']]
    reset = val['route'] % 2
    methods, compute, checks, paths, fits, curves = {}, {}, {}, {}, {}, {}
    splits = dict(room=val['room'].tolist(), route=val['route'].tolist(), mask=val['mask'].tolist(),
                  site=val['goal'].tolist(), goals=goals.tolist(), reset=reset.tolist())
    for key, values in splits.items():
        np.testing.assert_array_equal(values, reference[key])

    def evaluate(name, model, archived=None):
        path = H.roll(fv, np.random.default_rng(seed + 1), 'learned', model.eval())[1]
        paths[name] = torch.tensor(np.stack(path), dtype=torch.int16)
        p, final, early, hit = score(val, vv, path)
        after = np.array([table[(task, rm, start, site, cmd)] for rm, start, site, cmd
                          in zip(val['room'], reset, val['goal'], (p >= .5).astype(int))])
        metrics = dict(p=p, final=final, early=early, hit=hit, success=after == goals)
        methods[name] = {k: a.tolist() for k, a in metrics.items()}
        if archived:
            old = reference['methods'][archived]
            checks[name] = {k: float(np.max(np.abs(a.astype(float) - old[k]))) for k, a in metrics.items()}
            if name.startswith('b0_') and max(checks[name].values()) > 1e-4:
                raise ValueError(f'B0 replay failed {checks[name]}')
        print(stem, name, {k: round(float(a.mean()), 5) for k, a in metrics.items()})

    replay_threads = torch.get_num_threads()
    datasets = {}
    for obj in ('terminal', 'dense'):
        start = weights['selectors'][obj]
        before = time.perf_counter()
        rebuilt, sx, sy = H.fit_selector(db, v, raw, seed, obj == 'dense', return_records=True)
        diff = max((rebuilt.state_dict()[k] - val0).abs().max().item() for k, val0 in start.items())
        checks['rebuild_' + obj] = dict(max_difference=diff, records=len(sx),
                                        seconds=time.perf_counter() - before, threads=replay_threads)
        print(stem, obj, checks['rebuild_' + obj])
        if diff or len(sx) != 7 * 2304 * 9:
            raise ValueError(f'Cannot certify B0 training records {stem} {obj} {diff}')
        datasets[obj] = sx, sy
    torch.set_num_threads(2)
    for obj, (sx, sy) in datasets.items():
        start = weights['selectors'][obj]
        permutation = order(len(sx), seed)
        evaluate('b0_' + obj, D.selector(x.shape[-1], seed, start), obj)
        compute[obj] = {}
        for arm in ('dp', 'continued', 'original_batch'):
            name = arm + '_' + obj
            model = D.selector(x.shape[-1], seed, start)
            if arm == 'dp':
                budget, curve = measured(model, D.train, x, branches, prices, seed, obj == 'dense')
            else:
                batch = BATCH if arm == 'continued' else 1024
                budget, curve = measured(model, supervised, sx, sy, permutation, batch)
            compute[obj][arm], curves[name] = budget, curve
            print(name, budget)
            evaluate(name, model, 'warm_' + obj if arm == 'dp' else None)
            fits[name] = model.state_dict()
        if len({c['mac'] for c in compute[obj].values()}) != 1:
            raise ValueError('Unequal selector compute')
    result = dict(task=task, seed=seed, job=os.getenv('SLURM_JOB_ID'), methods=methods, checks=checks,
                  checkpoint_sha256=digest, compute=compute, **splits)
    args.out.mkdir(exist_ok=True, parents=True)
    args.save.mkdir(exist_ok=True, parents=True)
    torch.save(dict(paths=paths, fits=fits, curves=curves), args.save / (stem + '.pt'))
    dest = args.out / (stem + '.json')
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    temp.replace(dest)


if __name__ == '__main__':
    main()
