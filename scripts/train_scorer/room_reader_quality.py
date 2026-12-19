"""Cross frozen single-image readers, selector targets and deployment readouts on AI2-THOR."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.train_scorer import room_exact_dp as D
from scripts.train_scorer import room_feedback as H
from scripts.train_scorer.room_dp_imitation import imitation_costs
from scripts.train_scorer.room_feedback_reprice import score


READERS = ('rgb', 'early', 'flip', 'platt')
TRAIN = tuple(range(1, 17))
DEV = tuple(range(21, 26))


def labels(world):
    outcome = world['after'][None] == world['probes'][:, None, :, None]
    y = np.stack((~outcome[..., 0], outcome[..., 1]), -1).mean(axis=(1, 3))
    return torch.tensor(y.repeat(2, axis=1).reshape(-1), dtype=torch.float32)


def fit_reader(x, y, seed, epochs, flip=False):
    torch.manual_seed(seed)
    model = H.SiteReader()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    order = torch.Generator().manual_seed(seed)
    augment = torch.Generator().manual_seed(seed + 1000)
    for _ in range(epochs):
        for ix in torch.randperm(len(y), generator=order).split(64):
            batch = x[ix]
            if flip:
                mask = torch.rand(len(ix), generator=augment) < .5
                batch[mask] = batch[mask].flip(-1)
            loss = F.binary_cross_entropy_with_logits(model(batch), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def fit_platt(x, y, seed):
    folds = torch.arange(len(TRAIN)).repeat_interleave(48) % 4
    logits = torch.full_like(y, torch.nan)
    for k in range(4):
        hold = folds == k
        reader = fit_reader(x[~hold], y[~hold], seed, 45)
        with torch.no_grad():
            logits[hold] = reader(x[hold])
        print('training fold', k, 'held out', [r for r in TRAIN if (r - 1) % 4 == k])
    if not torch.isfinite(logits).all():
        raise ValueError('Incomplete out-of-fold predictions')
    params = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([params], max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        a, b = params[0].exp(), params[1]
        loss = F.binary_cross_entropy_with_logits(a * logits.double() + b, y.double())
        loss = loss + .001 * ((a - 1).square() + b.square())
        loss.backward()
        return loss

    opt.step(closure)
    a, b = params[0].exp().item(), params[1].item()
    if not (a > 0 and np.isfinite([a, b]).all()):
        raise ValueError('Invalid Platt parameters')
    return dict(a=a, b=b), logits


def readers(worlds, weights, seed, numeric_order=False):
    x = torch.cat([H.images(worlds[r]['rgb']) for r in TRAIN])
    y = torch.cat([labels(worlds[r]) for r in TRAIN])
    if x.shape != (768, 3, 40, 40) or y.shape != (768,):
        raise ValueError('Unexpected training views')
    rgb = H.SiteReader()
    rgb.load_state_dict(weights['reader'])
    order = TRAIN if numeric_order else tuple(r for r in worlds if r in TRAIN)
    if not numeric_order and torch.get_num_threads() != 4:
        raise ValueError('Use four CPU threads to reproduce the archived RGB reader')
    ix = torch.cat([torch.arange((r-1)*48, r*48) for r in order])
    if not numeric_order:
        reference = fit_reader(x[ix], y[ix], seed, 45)
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, weights['reader'][key], rtol=0., atol=0.)
        print('Verified all archived reader weights with training order', order)
    models = {'rgb': rgb.eval(), 'early': fit_reader(x[ix], y[ix], seed, 5),
              'flip': fit_reader(x[ix], y[ix], seed, 45, flip=True)}
    torch.set_num_threads(2)
    platt, oof = fit_platt(x, y, seed)
    with torch.inference_mode():
        for w in worlds.values():
            views = H.images(w['rgb'])
            z = {k: reader(views) for k, reader in models.items()}
            z['platt'] = platt['a'] * z['rgb'] + platt['b']
            for k, v in z.items():
                w['read_' + k] = v.sigmoid().reshape(8, 6).numpy()
    return dict(weights={k: v.state_dict() for k, v in models.items()}, platt=platt, oof=oof,
                training_order=list(order), verified_prefix=not numeric_order)


def raw_control(args, stem, start, target, width, digest, meta):
    if target == 'observed':
        directory = 'room_exact_dp_20261212'
        key = start + '_terminal'
    else:
        directory = 'room_learned_comparison_20261212/imitation' + ('_warm' if start == 'warm' else '')
        key = 'imitation_terminal'
    source = json.loads((args.out.parent / directory / (stem + '.json')).read_text())
    if source['checkpoint_sha256'] != digest or source.get('start', start) != start:
        raise ValueError('Wrong checkpoint or initialization')
    for k, v in meta.items():
        np.testing.assert_array_equal(v, source[k])
    prior = torch.load(args.save.parent / directory / (stem + '.pt'), map_location='cpu', weights_only=True)
    model = D.selector(width, source['seed'], prior['fits'][key])
    return model, source['curves'][key], prior['paths'][key], source['methods'][key], source['job']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'out', 'save'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--index', type=int, choices=range(6), required=True)
    parser.add_argument('--numeric-order', action='store_true', help='Reproduce the initial order sensitivity run')
    args = parser.parse_args()
    task, seed = ('open', 'switch')[args.index // 3], H.SEEDS[args.index % 3]
    stem = f'{task}-{seed}'
    print(stem, 'loading frozen reader and GLX capture')
    previous = args.out.parent / 'room_feedback_20261211'
    table = D.transitions(previous / 'deployment.json')
    checkpoint = args.work / 'fits' / task / f'seed_{seed}' / 'models.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    worlds = H.rooms(args.work, task)
    capture = json.loads((previous / f'{stem}.json').read_text())['capture']
    if set(worlds) != set(TRAIN + DEV):
        raise ValueError('Unexpected rooms')
    for r in worlds:
        source = json.loads((args.work / task / f'FloorPlan{r}.source').read_text())
        if source != capture[str(r)] or source['renderer'] != 'glx':
            raise ValueError(f'Capture changed for room {r}')
    db, val = [H.make_examples(worlds, split) for split in ('train', 'val')]
    records = readers(worlds, weights, seed, args.numeric_order)
    train = {k: H.sensors(worlds, db, 'read_' + k) for k in READERS}
    dev = {k: H.sensors(worlds, val, 'read_' + k) for k in READERS}
    f, fv = H.frame_features(db, train['rgb']), H.frame_features(val, dev['rgb'])
    for features in (f, fv):
        for i in (1, 2):
            np.testing.assert_array_equal(features[::3], features[i::3])
    branches, x = D.graph(f[::3])
    if x.shape[:2] != (768, 165) or len(fv) != 720:
        raise ValueError('Unmatched candidate count')
    D.check_tree(branches)
    goals = val['state'][np.arange(len(fv)), val['goal']]
    meta = dict(task=task, seed=seed, room=val['room'].tolist(), route=val['route'].tolist(),
                mask=val['mask'].tolist(), site=val['goal'].tolist(), reset=(val['route'] % 2).tolist(),
                goals=goals.tolist())

    def physically_score(p):
        commands = (p >= .5).astype(int)
        after = np.array([table[(task, rm, reset, site, cmd)] for rm, reset, site, cmd
                          in zip(meta['room'], meta['reset'], meta['site'], commands)])
        return dict(p=p.tolist(), success=(after == goals).tolist())

    result = dict(**meta, job=os.getenv('SLURM_JOB_ID'), checkpoint_sha256=digest,
                  training_order=records['training_order'], verified_prefix=records['verified_prefix'],
                  platt=records['platt'], controls={}, curves={}, methods={}, quality={})
    for key, values in dev.items():
        full = H.forecasts(val, values, H.T - 1, np.arange(H.T - H.R))[:, 0]
        result['quality'][key] = dict(
            full=physically_score(full),
            view_p=[worlds[r]['read_' + key].reshape(-1).tolist() for r in DEV],
            view_y=[worlds[r]['probes'].repeat(2, axis=1).reshape(-1).tolist() for r in DEV])

    paths, fits = {}, {}
    for reader, values in train.items():
        prices = {}
        if reader != 'rgb':
            prices['observed'] = [torch.from_numpy(c.reshape(-1, 3, c.shape[1]).mean(1))
                                  for c in H.tables(db, values)]
            prices['imitation'] = imitation_costs(db, values)
        for start in ('fresh', 'warm'):
            for target in ('observed', 'imitation'):
                name = f'{reader}_{start}_{target}'
                print(stem, name)
                if reader == 'rgb':
                    model, curve, old_path, ref, job = raw_control(
                        args, stem, start, target, x.shape[-1], digest, meta)
                else:
                    init = weights['selectors']['terminal'] if start == 'warm' else None
                    model = D.selector(x.shape[-1], seed, init)
                    curve = D.train(model, x, branches, prices[target], seed, dense=False)
                path = H.roll(fv, np.random.default_rng(seed + 1), 'learned', model.eval())[1]
                paths[name] = torch.tensor(np.stack(path), dtype=torch.int16)
                fits[name] = model.state_dict()
                result['curves'][name] = curve
                row = {}
                for readout, vv in dev.items():
                    p, final, _, hit = score(val, vv, path)
                    np.testing.assert_allclose(final, (p - goals)**2, rtol=0., atol=1e-6)
                    row[readout] = physically_score(p)
                row['hit'] = hit.tolist()
                if reader == 'rgb':
                    torch.testing.assert_close(paths[name], old_path, rtol=0, atol=0)
                    np.testing.assert_array_equal(ref['success'], row['rgb']['success'])
                    np.testing.assert_array_equal(ref['hit'], row['hit'])
                    np.testing.assert_allclose(ref['p'], row['rgb']['p'], rtol=0., atol=1e-5)
                    result['controls'][name] = job
                result['methods'][name] = row
                print(name, 'scored all readouts')

    args.save.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    saved = args.save / f'{stem}.pt'
    torch.save(dict(readers=records, paths=paths, fits=fits), saved.with_suffix('.tmp'))
    saved.with_suffix('.tmp').replace(saved)
    dest = args.out / f'{stem}.json'
    dest.with_suffix('.tmp').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    dest.with_suffix('.tmp').replace(dest)


if __name__ == '__main__':
    main()
