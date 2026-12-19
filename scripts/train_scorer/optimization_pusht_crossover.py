"""PushT B2b. Reuse the B2a training pools and change only their feedback."""
import fcntl
import hashlib
import json
import time

import numpy as np
import torch

from scripts.train_scorer import optimization_pusht_continue as C
from scripts.train_scorer.optimization_pusht_warm import digest, load, parse, write_json

F, DP = C.F, C.DP
KEYS = ('variant', 'reader', 'actor', 'reader_sha256', 'train', 'validation', 'torch')


def parser():
    p = parse()
    p.add_argument('--start', choices=('terminal', 'dense'), required=True)
    return p


def alternate(start):
    return {'dense': 'terminal', 'terminal': 'dense'}[start]


def records_digest(states, labels=None):
    hasher = hashlib.sha256(states.numpy().tobytes())
    if labels is not None:
        hasher.update(labels.numpy().tobytes())
    return hasher.hexdigest()


def setup(args):
    root, out, directory, data, d, train, val, meta = load(args)
    key = root.relative_to(args.artifacts)
    rebuilt = (args.version, args.seed, args.actor, args.start) == ('v5c', 29, 17, 'terminal')
    suffix = ('_rebuilt' if rebuilt else '') + '_20261212'
    base = 'optimization_pusht' + suffix
    cont = 'optimization_continue' + suffix
    original = args.artifacts.parent / base / key
    archive = args.out.parent / base / key
    root, out = root / ('from_' + args.start), out / ('from_' + args.start)
    if args.artifacts.name != 'optimization_crossover_20261212' or args.out.name != args.artifacts.name:
        raise ValueError('Write only to the isolated crossover study')
    for folder in (root, out):
        folder.mkdir(exist_ok=True)
    warm = original / f'warm_{args.start}.pt'
    teacher = json.loads((archive / warm.with_suffix('.json').name).read_text())
    if not (teacher['complete'] and teacher['objective'] == args.start
            and teacher['sha256'] == digest(warm) and all(meta[k] == teacher[k] for k in KEYS)):
        raise ValueError('B0 provenance mismatch')
    meta.update(ids=data['id'][val].tolist(), family=data['family'][val].tolist(),
                evaluation=['train_temperature', '1', '0.3', '0.1', 'greedy'],
                columns=['terminal', 'early', 'retention'], start=args.start, rebuilt_pair=rebuilt)
    return root, out, directory, data, d, train, val, meta, warm, teacher, cont, key


def checked_pools(directory, data, d, train, warm, teacher, source, rebuilt):
    if rebuilt:
        stored = C.load_model(warm.parent / 'terminal_records.pt')
        if stored['checkpoint'] != teacher['sha256']:
            raise ValueError('Rebuilt B0 has different source records')
        states, labels = stored['states'], stored['labels']
    else:
        # Only the first two fits affect the third-round pools. B2a already
        # verified all three fits and archived the exact final record digest.
        rng = np.random.default_rng(teacher['actor'])
        costs = F.held_costs(directory, d['q'], teacher['objective'] == 'dense')
        chunks, targets = [], []
        for rnd in range(3):
            sampled = (F.behavior_states(data, train, rng) if rnd == 0 else
                       F.own_states(d, torch.as_tensor(train), model, rng))
            if not np.isin(sampled[:, 0], train).all():
                raise ValueError('Unexpected split in reconstructed pool')
            current = torch.as_tensor(sampled)
            chunks.append(current)
            targets.append(F.targets(costs, current))
            states, labels = torch.cat(chunks), torch.cat(targets)
            if len(states) != teacher['states'][rnd]:
                raise ValueError('B0 pool count mismatch')
            if rnd < 2:
                model = F.fit(d, states, labels, teacher['actor'], 30)
            print('Reconstructed round', rnd + 1, len(states))
    if not (np.isin(states[:, 0].numpy(), train).all() and len(states) == source['records']
            and records_digest(states, labels) == source['record_sha256']):
        raise ValueError('Training pools differ from the verified B2a replay')
    return states, labels


def run(args):
    root, out, directory, data, d, train, val, meta, warm, teacher, cont, key = setup(args)
    if d['q'].device.type != 'cpu' or teacher['cpus'] != meta['cpus']:
        raise RuntimeError('Replay requires the original CPU thread count')
    start = args.start
    objective = alternate(start)
    reference = f'B0_more_{start}'
    name = f'B0_more_{objective}'
    orig = args.out.parent / cont / key / (reference + '.json')
    prev = args.artifacts.parent / cont / key / (reference + '.pt')
    source = json.loads(orig.read_text())
    match = C.budget(teacher, int(d['q'].max()))
    if not (source['complete'] and source['arm'] == 'B0_more' and source['objective'] == start
            and source['teacher'] == teacher['sha256'] and source['replay_verified']
            and source['sha256'] == digest(prev)
            and all(source[k] == meta[k] for k in (*KEYS, 'ids', 'family', 'cpus'))
            and all(source[k] == v for k, v in match.items())):
        raise ValueError('Invalid prior continuation')
    target, weights = out / (name + '.json'), root / (name + '.pt')
    with (root / 'ce.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            record = json.loads(target.read_text())
            cached = json.loads((out / orig.name).read_text())
            if (record['complete'] and record['sha256'] == digest(weights)
                    and record['teacher'] == teacher['sha256'] and cached['source_sha256'] == digest(orig)
                    and record['state_sha256'] == cached['state_sha256']):
                print('Verified existing CE crossover')
                return
            raise ValueError('Stale crossover receipt')
        begin = time.monotonic()
        states, original_labels = checked_pools(directory, data, d, train, warm, teacher, source,
                                               meta['rebuilt_pair'])
        pool_hash = records_digest(states)
        print('Verified B2a records', source['record_sha256'], 'state hash', pool_hash)
        labels = F.targets(F.held_costs(directory, d['q'], objective == 'dense'), states)
        changed = int((labels != original_labels).any(dim=1).sum())
        if not changed or not torch.isfinite(labels).all():
            raise ValueError('Invalid crossed labels')
        replay_seconds = time.monotonic() - begin
        model = F.R.Scorer().eval()
        model.load_state_dict(C.load_model(warm))
        costs = DP.tables(directory, data, torch.device('cpu'))
        initial = C.evaluate(model, data, d, costs, val)
        np.testing.assert_array_equal(np.asarray(initial)[:, -1], np.asarray(source['initial'])[:, -1])
        write_json(out / orig.name, dict(source, start=start, state_sha256=pool_hash,
                                        rebuilt_pair=meta['rebuilt_pair'], source_sha256=digest(orig)))
        print('Loaded', key, start, 'relabelled for', objective, 'changed', changed)
        begin = time.monotonic()
        history = C.continue_fit(model, d, states, labels, args.actor, match['pools'])
        seconds = time.monotonic() - begin
        final = C.evaluate(model, data, d, costs, val)
        F.atomic_save(model.state_dict(), weights)
        write_json(target, dict(**meta, **match, arm='B0_more', objective=objective,
                    teacher=teacher['sha256'], replay_verified=True, replay_seconds=replay_seconds,
                    state_sha256=pool_hash, record_sha256=records_digest(states, labels),
                    source_record_sha256=source['record_sha256'], changed=changed, records=len(states),
                    history=history, updates=sum(h['updates'] for h in history), seconds=seconds,
                    initial=initial, final=final, sha256=digest(weights), complete=True))
        print('Greedy before / after', np.mean(initial, 0)[-1], np.mean(final, 0)[-1])


if __name__ == '__main__':
    run(parser().parse_args())
