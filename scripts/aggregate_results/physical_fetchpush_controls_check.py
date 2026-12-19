"""Reconstruct the FetchPush insert control audit from bank trajectories and recorded training settings."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from scripts.aggregate_results import physical_fetchpush_insert_physics as A

ROOT, OUT = A.A.ROOT, A.OUT
PAIRS = np.array(list(combinations(range(8), 2)))
GOALS = np.arange(5)
DRAWS = np.random.default_rng(191223).integers(48, size=(20000, 48))
SEEDS = (17, 29, 43)
COMPARE = ('fifo', 'first', 'coverage', 'random', 'fastest', 'single_gain', 'goal_cover', 'target_ids')
equal = np.testing.assert_array_equal


def read_inputs(data, sensor, mm, angle):
    base, extra, _ = data
    def join(k):
        return A.cross(base[k], extra[k])
    targets = A.cross(*(A.check_labels(b, mm, angle) for b in (base, extra))).reshape(-1, 16, 5)
    invalid = join('violation') | (join('tilt') > 10)
    yaw = join('yaw')
    if sensor == 'yaw':
        measured = np.where(invalid, 15, np.rint(yaw/7.5).clip(-7, 7)+7)
    else:
        nearest = np.abs((yaw[..., None]-15*(GOALS-2)+180) % 360-180).argmin(-1)
        status = np.where(invalid, 0, 1+(join('distance') < mm/1000))
        measured = 5*status+nearest
    bins = measured.reshape(-1, 16).astype(int)
    commands = base['sequence'][:, :8].repeat(27, 0)
    assert (np.diff(np.sort(commands, axis=1), axis=1) > 0).all()
    assert bins.min() >= 0 and bins.max() <= 15
    x = (commands*16+np.take_along_axis(bins, commands, 1)).astype(np.uint8)
    return bins, targets, x


def check_gru(train, yt, x, logs, refit):
    if refit:
        sys.path.append(str(Path(sys.base_prefix)/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages'))
        from scripts.evaluate.physical_fetch_gru import fit
    answer = {}
    def deterministic(inputs, outputs):
        _, idx, inv = np.unique(inputs, axis=0, return_index=True, return_inverse=True)
        equal(outputs[idx][inv], outputs)
        return len(idx)
    for seed in SEEDS:
        k = f'gru_{seed}'
        log = logs[k]
        meta = dict(parameter_count=11944, bytes=2, seed=seed, epochs=60, updates=2460,
                    batch_size=64, threads=1, writes=x.size, action_tables=len(x))
        assert all(log['fit'][name] == v for name,v in meta.items())
        state, action = np.asarray(log['memory']), np.asarray(log['actions'])
        assert state.shape == (len(x), 2) and state.min() >= 1 and state.max() <= 255
        nh, ns = deterministic(x, state), deterministic(state, action)
        if refit:
            replay = fit(train, yt, x, seed=seed)
            equal(replay['state'], state)
            equal(replay['decisions'], action)
            assert all(replay[name] == v for name, v in meta.items())
        answer[k] = dict(distinct_streams=nh, distinct_states=ns, refitted=refit)
    return answer


class Response:
    def __init__(self, train, yt):
        self.prior = yt.mean(0)
        self.outcomes = yt.reshape(len(train), -1).astype(float)
        self.miss = np.arange(256)[:, None] % 16 != train.T[np.arange(256)//16]
        self.measured = self.prior.repeat(16, axis=0)
        for token in range(256):
            mask = ~self.miss[token]
            if mask.any():
                self.measured[token] = yt[mask, token//16].mean(0)
        self.gains = np.maximum(0., self.measured-self.prior.max(0))

    def __call__(self, obs):
        pred = np.empty((len(obs), 16, 5))
        for start in range(0, len(obs), 512):
            z = obs[start:start+512]
            mismatch = self.miss[z].sum(1)
            weights = np.exp(-2.*(mismatch-mismatch.min(1, keepdims=True)))
            post = (weights/weights.sum(1, keepdims=True)) @ self.outcomes
            part = post.reshape(-1, 16, 5)
            part[np.arange(len(z))[:, None], z//16] = self.measured[z]
            pred[start:start+len(z)] = part
        return pred


def indices(pair):
    return pair[..., 0].astype(int)*256+pair[..., 1]


def commands(model, x):
    all_pairs = x[:, PAIRS]
    pairs = np.unique(all_pairs.reshape(-1, 2), axis=0)
    choices = model(pairs).argmax(1)
    lookup = np.full((65536, 5), -1, dtype=int)
    for z in (pairs, pairs[:, ::-1]):
        lookup[indices(z)] = choices
    prior = np.tile(model.prior.argmax(0), (len(x), 1))
    single = model(np.arange(256)[:, None]).argmax(1)
    table = np.concatenate((prior[:, None], single[x], lookup[indices(all_pairs)]), axis=1)
    assert table.shape == (1296, 37, 5)
    return lookup, table


def retention(model, x, lookup):
    rng = np.random.default_rng(191210)
    random = x[:, :2].copy()
    cover = random.copy()
    proj = np.repeat(cover[:, None, :], 6, axis=1)
    remain = np.array([[1, 2], [0, 2], [0, 1]])
    rows = np.arange(len(x))
    for i, tok in enumerate(x[:, 2:].T, 2):
        slot = rng.integers(i+1, size=len(x))
        hit = slot < 2
        random[hit, slot[hit]] = tok[hit]
        pairs = np.column_stack((cover, tok))[:, remain]
        cover = pairs[rows, model.gains[pairs].max(axis=2).mean(axis=2).argmax(1)]
        pool = np.concatenate([proj, np.broadcast_to(tok[:, None, None], (len(x), 6, 1))], axis=2)
        unique, inv = np.unique(pool.reshape(-1, 3), axis=0, return_inverse=True)
        pairs = unique[:, remain]
        acts = lookup[indices(pairs)]
        assert acts.min() >= 0
        score = np.take_along_axis(model(unique), acts, 1)
        utilities = np.concatenate((score.mean(2, keepdims=True), score), axis=2)
        drop = utilities.argmax(1)
        inv = inv.reshape(-1, 6)
        proj = pairs[inv, drop[inv, np.arange(6)]]
    return dict(random=random, goal_cover=cover, project=proj[:, 0], advance=proj[:, 1:])


def fixed(model, inputs, x, record):
    gain = model.gains[16*np.arange(16)+inputs].mean(0)
    best = max(combinations(range(16), 2), key=lambda pair: gain[list(pair)].max(0).mean())
    equal(best, record['preferred_ids'])
    priority = list(dict.fromkeys([*best, *np.argsort(-gain.mean(1), kind='stable')]))
    rank = np.argsort(priority)
    def choose(score):
        return np.take_along_axis(x, np.argsort(-score, axis=1, kind='stable')[:, :2], axis=1)
    return dict(first=x[:, :2], fifo=x[:, -2:], coverage=x[:, [0, 7]],
                fastest=choose(x.astype(int)//16), single_gain=choose(model.gains[x].mean(2)),
                target_ids=choose(-rank[x//16]))


def compact(model, inputs, x, record, minimum):
    gain = model.gains[16*np.arange(16)+inputs].mean(0)
    slots = np.argsort(-gain.mean(0), kind='stable')[:4]
    equal(slots, record['packed_slots'])
    result = np.tile(model.prior.argmax(0), (len(x), 1))
    for g in slots:
        val = model.measured[x, g]
        good = (val >= minimum) & (val > model.prior[:, g].max())
        final = np.where(good, np.arange(8), -1).max(1)
        valid = final >= 0
        result[valid, g] = x[valid, final[valid]]//16
    return result, (result[:, slots]*16**np.arange(4)).sum(1)


def recent(a, b, yt):
    def offset(d):
        h = d[0]['history'][:, -1]
        return h[:, 3:5]-h[:, :2]
    dist2 = np.square(offset(a)[None]-offset(b)[:, None]).sum(2)
    pred = np.exp(-.5*dist2/1e-6) @ yt.reshape(96, 27, 80).mean(1)
    return pred.reshape(48, 16, 5).argmax(1).repeat(27, axis=0)


def direct_measurement(model, x, y):
    utility = np.tile(model.prior, (len(x), 1, 1))
    for token in x.T:
        idx = (np.arange(len(x)), token//16)
        utility[idx] = y[idx].astype(int)*3-1
    return utility.argmax(1)


def validate(scores, values):
    assert scores.keys() == values.keys()
    errors = []
    for name, v in values.items():
        assert v.shape == (48,)
        ci = np.quantile(v[DRAWS].mean(axis=1), [.025, .975])
        s = scores[name]
        expected = np.r_[v, v.mean(), ci]
        saved = np.r_[s['families'], s['mean'], s['ci']]
        np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-12, err_msg=name)
        errors.append(float(np.abs(saved-expected).max()))
    return max(errors)


def check(a, b, sensor, mm, deg, record, refit):
    assert record['independent_families'] == 48
    inputs, yt, train = read_inputs(a, sensor, mm, deg)
    _, y, x = read_inputs(b, sensor, mm, deg)
    model = Response(inputs, yt)
    lookup, table = commands(model, x)
    memories = {**retention(model, x, lookup), **fixed(model, inputs, x, record)}
    actions = dict(prior=table[:, 0], recent=recent(a, b, yt), full=model(x).argmax(1),
                   exact_measurement=direct_measurement(model, x, y))
    for k, v in memories.items():
        assert v.dtype == np.uint8
        if k == 'advance':
            actions[k] = lookup[indices(v), GOALS]
        else:
            actions[k] = lookup[indices(v)]
    for k, t in [('packed75', .75), ('packed', 0.)]:
        actions[k], memories[k] = compact(model, inputs, x, record, t)
        assert ((0 <= memories[k]) & (memories[k] < 65536)).all()
    logs = record['logs']
    for k, v in actions.items():
        equal(v, logs[k]['actions'], err_msg=k)
        if k in memories:
            equal(memories[k], logs[k]['memory'], err_msg=k)
        else:
            assert logs[k]['memory'] is None
    gru = check_gru(train, yt, x, logs, refit) if (mm, deg) == A.CASES[0] else {}
    assert set(logs) == set(actions) | set(gru)
    for name in gru:
        actions[name] = np.asarray(logs[name]['actions'])
    def hits(v):
        assert v.shape == (len(x), 5) and v.min() >= 0 and v.max() < 16
        return y[np.arange(len(x))[:, None], v, GOALS].sum(1)
    def family(v):
        return v.reshape(48, 27).sum(1)/135
    counts = {k:hits(v) for k,v in actions.items()}
    values = {k:family(v) for k,v in counts.items()}
    outcomes = y[np.arange(len(x))[:, None, None], table, GOALS]
    shared = outcomes.sum(2).max(1)
    aware = outcomes.any(1).sum(1)
    assert (shared <= aware).all() and (counts['advance'] <= aware).all()
    for k in (*COMPARE, 'project', 'prior'):
        assert (counts[k] <= shared).all()
    values.update(privileged=family(shared), privileged_early=family(aware))
    controls = [*COMPARE, 'packed75', 'packed']
    if gru:
        values['gru'] = np.mean([values[k] for k in gru], axis=0)
        controls.append('gru')
    best = max(controls, key=lambda k:values[k].mean())
    assert best == record['best']
    for k in ('full', 'project', 'exact_measurement'):
        for z in ('prior', 'recent'):
            values[f'{k}_over_{z}'] = values[k]-values[z]
    values['recovery_margin'] = values['project_over_recent']-.7*values['full_over_recent']
    values['lead'] = values['project']-values[best]
    values['upper_lead'] = values['privileged']-values[best]
    values['early_gain'] = values['advance']-values['project']
    error = validate(record['scores'], values)
    keys = ('recent', 'full', 'project', best, 'privileged', 'privileged_early',
            'lead', 'upper_lead', 'full_over_recent', 'recovery_margin')
    return dict(best=best, gru=gru, action_count=len(actions)*5*len(x),
                subset_goal_count=outcomes.size, interval_count=len(values), largest_error=error,
                tied_shared_maxima=int(((outcomes.sum(2) == shared[:, None]).sum(1) > 1).sum()),
                recovery=float(values['project_over_recent'].mean()/values['full_over_recent'].mean()),
                checked={k:dict(mean=float(values[k].mean()),
                    ci=np.quantile(values[k][DRAWS].mean(1), [.025, .975]).tolist()) for k in keys})


def run(refit):
    a, b = A.read('train'), A.read('dev')
    equal(a[0]['seed'], np.arange(40500, 40596))
    equal(b[0]['seed'], np.arange(40600, 40648))
    paths = [Path(__file__), Path(A.__file__), Path(A.A.__file__), OUT/'scores.json',
             *(A.WORK/f'{stem}.npz' for stem in ('dev','train','insert_dev','insert_train'))]
    checks = {}
    for name in ('scores', 'insert_yaw_scores', 'insert_coarse_scores'):
        path = OUT/f'{name}.json'
        paths.append(path)
        source = json.loads(path.read_text())
        for file, sha in source['hashes'].items():
            assert A.A.digest(ROOT/file) == sha, file
            paths.append(ROOT/file)
        if name == 'scores':
            continue
        sensor = name.split('_')[1]
        assert set(source['results']) == {f'{m}_{d}' for m, d in A.CASES}
        for mm, deg in A.CASES:
            key = f'{sensor}_{mm}_{deg}'
            r = checks[key] = check(a, b, sensor, mm, deg, source['results'][f'{mm}_{deg}'], refit)
            print(key, r['best'], r['largest_error'], r['checked']['upper_lead'], flush=True)
    return dict(hashes={str(f.relative_to(ROOT)):A.A.digest(f) for f in sorted(set(paths))},
                train_families=96, development_families=48, alternatives=27, goals=5, probes=8,
                resamples=20000, bootstrap_seed=191223, refitted=refit, numpy=np.__version__,
                totals={n:sum(r[n] for r in checks.values()) for n in
                        ('action_count','subset_goal_count','interval_count')}, checks=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refit', action='store_true', help='Replay all six logged recurrent fits')
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    result = run(args.refit)
    print(result['totals'])
    if args.save:
        with (OUT/'control_check.json').open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
