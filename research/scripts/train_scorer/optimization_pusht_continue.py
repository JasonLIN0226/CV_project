"""Continue PushT B0 supervision for the same extra selector MACs as B3/B4."""
import fcntl
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_compute import matching
from scripts.train_scorer.optimization_pusht_warm import digest, load, parse, write_json

F, DP = B.F, B.DP
ARM = 'B0_more'


def budget(teacher, last):
    graph = matching(teacher, last)
    width = 256
    pool_mac = 3 * (2 * F.R.FEAT * width + 9 * width**2 + 3 * width)
    updates = DP.EPOCHS * (teacher['train'] // DP.BATCH)
    if teacher['train'] % DP.BATCH or updates != 1350:
        raise ValueError('Unexpected DP budget')
    target = updates * graph['dp_step_mac']
    pools = round(target / pool_mac)
    if 2 * abs(pools * pool_mac - target) > pool_mac:
        raise ValueError('Budget mismatch')
    return dict(target_mac=target, actual_mac=pools * pool_mac, pool_mac=pool_mac,
                pools=pools, dp_steps=updates, warm_mac=graph['teacher_mac'])


def replay(directory, data, d, ids, actor, teacher, checkpoint):
    """Reconstruct the final training records, proving replay against the saved B0."""
    rng = np.random.default_rng(actor)
    costs = F.held_costs(directory, d['q'], teacher['objective'] == 'dense')
    states = labels = model = None
    for rnd in range(3):
        sampled = (F.behavior_states(data, ids, rng) if rnd == 0 else
                   F.own_states(d, torch.as_tensor(ids), model, rng))
        if not np.isin(sampled[:, 0], ids).all():
            raise ValueError('Unexpected rows in supervised fit')
        current = torch.as_tensor(sampled)
        target = F.targets(costs, current)
        states = current if states is None else torch.cat((states, current))
        labels = target if labels is None else torch.cat((labels, target))
        if len(states) != teacher['states'][rnd]:
            raise ValueError('Replay pool count differs from archived B0')
        model = F.fit(d, states, labels, actor, 30)
        print('Replayed B0 round', rnd + 1, 'pools', len(states), flush=True)
        print('Training records SHA256', hashlib.sha256(
            states.numpy().tobytes() + labels.numpy().tobytes()).hexdigest(), flush=True)
    rebuilt = model.state_dict()
    if rebuilt.keys() != checkpoint.keys() or any(
            not torch.equal(rebuilt[key], checkpoint[key]) for key in checkpoint):
        print('Largest weight differences', {k: float((rebuilt[k] - checkpoint[k]).abs().max())
                                              for k in rebuilt.keys() & checkpoint.keys()})
        raise ValueError(f'B0 replay did not reproduce the archived weights from {teacher["host"]}')
    model.load_state_dict(checkpoint)
    return model, states, labels


def continue_fit(model, d, states, labels, actor, pools):
    x = torch.cat([F.features(d, s[:, 0], s[:, 1], s[:, 2:]) for s in states.split(4096)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=DP.LR, weight_decay=DP.DECAY)
    generator = torch.Generator().manual_seed(actor)
    for _ in range(30):
        torch.randperm(len(states), generator=generator)
    history = []
    remaining = pools
    model.train()
    while remaining:
        order = torch.randperm(len(states), generator=generator)[:remaining]
        total = 0.
        for ix in order.split(1024):
            loss = -(labels[ix] * model(x[ix]).log_softmax(-1)).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(ix)
        if not math.isfinite(total):
            raise FloatingPointError('Nonfinite supervised loss')
        remaining -= len(order)
        history.append(dict(pools=len(order), loss=total / len(order), updates=math.ceil(len(order)/1024)))
        if len(history) % 20 == 0 or not remaining:
            print('Continuation pass', len(history), 'remaining pools', remaining, flush=True)
    if sum(h['pools'] for h in history) != pools:
        raise ValueError('Unexpected supervised compute')
    model.eval()
    return history


def evaluate(model, data, d, costs, val, tau=1.):
    rows = torch.as_tensor(val)
    marker = torch.as_tensor(data['marker'][val])
    return torch.cat([B.evaluate(model, d, costs, batch, marker[k:k+len(batch)], tau)
                      for k, batch in zip(range(0, len(rows), 32), rows.split(32))]).tolist()


def load_model(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def rescore(args, old_root, old_out, out, meta, teacher, data, d, costs, val):
    """Use identical CPU scoring for both DP arms, including their shared start."""
    obj = args.objective
    for arm in ('B3', 'B4'):
        name = f'{arm}_{obj}'
        report = old_out / f'{name}.json'
        if not report.exists() and not args.score_only:
            print('Waiting on archived DP run', name)
            continue
        dp = json.loads(report.read_text())
        if not (dp['complete'] and dp['metadata']['teacher'] == teacher['sha256']
                and dp['metadata']['arm'] == arm and dp['metadata']['objective'] == obj
                and dp['updates'] == 1350 and len(dp['history']) == 31
                and all(dp[k] == meta[k] for k in ('variant', 'reader', 'actor', 'reader_sha256',
                                                   'ids', 'family', 'torch'))):
            raise ValueError(f'Mismatched DP receipt for {name}')
        path = old_root / name / 'epoch_30.pt'
        if not path.exists() and not args.score_only:
            print('Archived weights unavailable', path)
            continue
        model = F.R.Scorer().eval()
        model.load_state_dict(load_model(path))
        final = evaluate(model, data, d, costs, val, B.temperature(arm, 29))
        diff = np.abs(np.asarray(final) - np.asarray(dp['final']))
        print(name, 'CPU vs GPU max greedy difference', diff[:, -1].max())
        write_json(out / f'{name}_cpu.json', dict(
            **meta, arm=arm, objective=obj, teacher=teacher['sha256'],
            sha256=digest(path), source_sha256=digest(report), final=final,
            max_greedy_diff=diff[:, -1].max().item(), complete=True))


def run(args):
    recovered = None
    if args.recover:
        from copy import copy
        from scripts.train_scorer.optimization_pusht_warm import warm as recover_warm
        if args.objective != 'terminal' or args.score_only:
            raise ValueError('Order-preserving recovery requires a terminal fit')
        source = copy(args)
        if args.rebuild_pair:
            if (args.version, args.seed, args.actor) != ('v5c', 29, 17):
                raise ValueError('Only the unrecovered pair may be rebuilt')
            if any(path.name != 'optimization_pusht_rebuilt_20261212'
                   for path in (args.base_artifacts, args.base_out)):
                raise ValueError('A rebuild must not write to the original study')
            source.artifacts, source.out = args.base_artifacts, args.base_out
        else:
            source.artifacts = args.artifacts / 'replay' / args.recover / 'weights'
            source.out = args.artifacts / 'replay' / args.recover / 'receipts'
        recovered = recover_warm(source, return_terminal=True)
        if recovered is None:
            raise RuntimeError('Use a new replay directory')
    root, out, directory, data, d, train, val, meta = load(args)
    if d['q'].device.type != 'cpu':
        raise RuntimeError('Use a CPU worker to replay the original B0')
    key = root.relative_to(args.artifacts)
    old_root, old_out = args.base_artifacts / key, args.base_out / key
    if old_root.resolve() == root.resolve() or old_out.resolve() == out.resolve():
        raise ValueError('Use a separate output directory')
    obj = args.objective
    warm = old_root / f'warm_{obj}.pt'
    teacher = json.loads((old_out / f'warm_{obj}.json').read_text())
    if not (teacher['complete'] and teacher['objective'] == obj
            and teacher['sha256'] == digest(warm)
            and all(meta[k] == teacher[k] for k in ('variant', 'reader', 'actor', 'reader_sha256',
                                                    'train', 'validation', 'torch', 'cpus'))):
        raise ValueError(f'Inputs do not match B0 (expected {teacher["cpus"]} threads)')
    meta.update(ids=data['id'][val].tolist(), family=data['family'][val].tolist(),
                evaluation=['train_temperature', '1', '0.3', '0.1', 'greedy'],
                columns=['terminal', 'early', 'retention'])
    name = f'{ARM}_{obj}'
    report, weights = out / f'{name}.json', root / f'{name}.pt'
    with (root / f'{name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        match = budget(teacher, int(d['q'].max()))
        print(meta['host'], key, obj, teacher['host'], match, flush=True)
        if report.exists():
            existing = json.loads(report.read_text())
            if not (existing['complete'] and existing['sha256'] == digest(weights)
                    and existing['teacher'] == teacher['sha256'] and existing['replay_verified']
                    and all(existing[k] == v for k, v in match.items())):
                raise ValueError('Existing continuation receipt does not match')
            costs = DP.tables(directory, data, torch.device('cpu'))
        else:
            if args.score_only:
                raise FileNotFoundError(report)
            start = time.monotonic()
            if recovered is None:
                model, states, labels = replay(directory, data, d, train, args.actor, teacher, load_model(warm))
                replay_seconds = time.monotonic() - start
            else:
                model, states, labels = recovered
                replay_meta = json.loads((source.out / key / 'warm_terminal.json').read_text())
                if replay_meta['states'] != teacher['states']:
                    raise ValueError('Different replay counts')
                original = load_model(warm)
                F.atomic_save(dict(states=states, labels=labels, checkpoint=teacher['sha256']),
                              source.artifacts / key / 'terminal_records.pt')
                print('Recovery SHA256', hashlib.sha256(
                    states.numpy().tobytes() + labels.numpy().tobytes()).hexdigest())
                for k, param in model.state_dict().items():
                    torch.testing.assert_close(param, original[k], rtol=0., atol=0.)
                model.load_state_dict(original)
                replay_seconds = replay_meta['seconds']
                meta['recovery'] = args.recover
                meta['rebuilt_pair'] = args.rebuild_pair
                if args.rebuild_pair:
                    old = args.base_out.parent / 'optimization_pusht_20261212' / key / 'warm_terminal.json'
                    meta['historical_sha256'] = json.loads(old.read_text())['sha256']
            origin = 'new shared B0' if args.rebuild_pair else 'archived B0'
            print('Verified', origin, 'exactly in', replay_seconds, 'seconds', flush=True)
            record_hash = hashlib.sha256(states.numpy().tobytes() + labels.numpy().tobytes()).hexdigest()
            costs = DP.tables(directory, data, torch.device('cpu'))
            initial = evaluate(model, data, d, costs, val)
            start = time.monotonic()
            history = continue_fit(model, d, states, labels, args.actor, match['pools'])
            seconds = time.monotonic() - start
            final = evaluate(model, data, d, costs, val)
            F.atomic_save(model.state_dict(), weights)
            write_json(report, dict(**meta, **match, arm=ARM, objective=obj, teacher=teacher['sha256'],
                                    replay_verified=True, replay_seconds=replay_seconds,
                                    record_sha256=record_hash, records=len(states), history=history,
                                    updates=sum(h['updates'] for h in history), seconds=seconds,
                                    initial=initial, final=final, sha256=digest(weights), complete=True))
            print(name, 'greedy before / after',
                  np.mean(initial, 0)[-1], np.mean(final, 0)[-1], flush=True)
        rescore(args, old_root, old_out, out, meta, teacher, data, d, costs, val)


if __name__ == '__main__':
    parser = parse()
    parser.add_argument('--base-artifacts', type=Path, required=True)
    parser.add_argument('--base-out', type=Path, required=True)
    parser.add_argument('--objective', choices=('terminal', 'dense'), required=True)
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--recover', help='Rebuild terminal data with original warm-start execution order')
    parser.add_argument('--rebuild-pair', action='store_true')
    run(parser.parse_args())
