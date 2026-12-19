"""E4 interventions on the load across physically executed, reseated calibration shots."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import fetch_extension as f

X, OUT, L = f.X, f.OUT, f.L


def mix(x, seed=148221):
    grouped = x.reshape(-1, 3, 3, 8)
    assert np.all(grouped//16 == grouped[:, :1, :1]//16)
    rng = np.random.default_rng(seed)
    order = np.asarray([[rng.permutation(3) for _ in range(8)] for _ in grouped]).transpose(0, 2, 1)
    mixed = np.take_along_axis(grouped, order[:, None], 2)
    np.testing.assert_array_equal(np.sort(mixed, axis=2), np.sort(grouped, axis=2))
    return mixed.reshape(-1, 8), order


def marginalize(model):
    weights = np.exp(-model.alpha*model.error.reshape(256, -1, 3))
    model.error = (-np.log(weights.mean(2))/model.alpha).repeat(3, 1)


class MixtureBelief(f.Belief):
    def __init__(self, model, train_x):
        self.model = model
        self.code = np.zeros((16384, len(model.out)), np.float32)
        self.code[1:257] = model.error
        rng = np.random.default_rng(17)
        n = len(self.code) - 257
        sample = rng.integers(0, len(train_x), n)
        length = rng.integers(2, 9, n)
        for k in range(8):
            self.code[257:] += model.error[train_x[sample, k]]*(k < length[:, None])
        self.root = np.empty_like(self.code, dtype=np.float32)
        for i in range(0, len(self.code), 256):
            self.root[i:i+256] = self.sqrt_density(self.code[i:i+256])


def score(actions, y):
    assert actions.shape == (48,3,3,3,15) and y.shape == (48,3,3,16,15)
    return np.take_along_axis(y[:, :, None], actions[..., None, :], 4)[..., 0, :]


def swap(actions, y):
    return np.mean([score(np.roll(actions, shift, axis=1), y) for shift in range(3)], axis=0)


def evaluate(model, belief, x, dist, recent_only, y, previous):
    n = len(x)
    values, records, eligible = {}, {}, []
    def select(memory, stream=False, feedback=True):
        costs = belief.code[memory] if stream else model.error[memory].sum(1)
        actions = model.values(costs.repeat(3, axis=0), dist if feedback else 0).argmax(1)
        return actions.reshape(48,3,3,3,15)
    def run(name, write, simple=False, feedback=True, stream=False, reactive=False):
        start, count = perf_counter(), model.calls
        mem = write()
        actions = recent_only if reactive else select(mem, stream, feedback)
        elapsed = perf_counter() - start
        successful = score(actions, y)
        values[name] = f.family(successful)
        if simple:
            eligible.append(name)
        if name in ('middle', 'causal', 'belief', 'full', 'reactive'):
            values[name+'_independent'] = f.family(swap(actions, y))
            values[name+'_alignment'] = values[name]-values[name+'_independent']
        records[name] = dict(memory=mem.tolist(), bytes=mem.nbytes//n, actions=actions.tolist(),
                             seconds=elapsed, calls=(model.calls-count) if not reactive else 3*n)
        return mem
    run('recent', lambda:x[:, :0], True)
    run('reactive', lambda:x[:, :0], True, reactive=True)
    run('full', lambda:x)
    pair = run('causal', lambda:f.project(model,x))
    idx = f.C.simple(x)
    del idx['medium_fast'], idx['motion']
    idx.update(contact=idx['first'], middle=f.C.select_by(-abs(x.astype(int)//16-8)),
               high=f.C.select_by((x.astype(int)%16)//2))
    for key, ids in idx.items():
        run(key, lambda:np.take_along_axis(x, ids, 1), True)
    run('belief', lambda:belief.retain(x), True, stream=True)
    for name, mem in [('middle',np.take_along_axis(x, idx['middle'], 1)), ('causal',pair), ('full',x)]:
        run(name+'_blind', lambda:mem, feedback=False)
        values[name+'_feedback'] = values[name]-values[name+'_blind']
    for name in ('causal','full'):
        values[name+'_feedback_change'] = values[name+'_feedback'] - previous['feedback_on_'+name]['families']
        values[name+'_transfer_change'] = values[name] - previous[name]['families']
    outcomes = np.stack([score(select(x[:, ij]),y) for ij in f.PAIRS],axis=3)
    assert outcomes.shape == (48,3,3,28,3,15)
    values['shared_bound'] = f.family(outcomes.mean((4,5)).max(3))
    values['load_bound'] = f.family(outcomes.mean(5).max(3))
    values['load_disclosure'] = values['load_bound']-values['shared_bound']
    assert np.all(values['causal'] <= values['shared_bound']+1e-12)
    assert np.all(values['middle'] <= values['shared_bound']+1e-12)
    assert np.all(values['load_disclosure'] >= -1e-12)
    assert np.allclose(values['reactive_alignment'],0)
    best = max(eligible, key=lambda k:values[k].mean())
    baseline = max(('recent','reactive'),key=lambda k:values[k].mean())
    values['history_gain'] = values['full'] - values[baseline]
    values['causal_gain'] = values['causal'] - values[baseline]
    values['recovery_excess'] = values['causal_gain']-.70*values['history_gain']
    values['lead'] = values['causal']-values[best]
    values['headroom'] = values['shared_bound']-values[best]
    values['headroom_vs_middle'] = values['shared_bound']-values['middle']
    print('best',best,'baseline',baseline)
    estimates = f.C.summarize(values)
    for key, r in estimates.items():
        print(key, round(100*r['mean'],2),np.round(np.asarray(r['ci'])*100,2),flush=True)
    return dict(scores=estimates, records=records, best=best, baseline=baseline,
                shared_bytes=belief.code.nbytes+belief.root.nbytes)


def main():
    start = perf_counter()
    freeze = json.loads((OUT / 'calibration.json').read_text())
    assert freeze['inputs'] == f.hashes()
    previous = json.loads((OUT / 'scores.json').read_text())['matched']['scores']
    a, obs = f.training()
    current = dict(np.load(f.BUILD/'matched.npz'))
    source = f.S.source('dev')
    np.testing.assert_array_equal(source['seed'], current['seed'])
    current['sequence'] = source['sequence']
    recent, y = f.physical(current, current, True)
    recent_only = f.fit.neighbor_distance(obs['recent'], recent, 'response_motion')
    d = recent_only.reshape(48,3,1,3,-1).repeat(3, axis=2).reshape(1296,-1)
    reactive = f.fit.choose(obs['y'], d, 31).reshape(48,3,3,3,15)
    x, assignment = mix(f.writes(a, current))
    records = {}
    for mode in ('frozen', 'marginal'):
        model = f.Decoder(a, obs['y'], freeze['selected'])
        if mode == 'marginal':
            marginalize(model)
        belief = (f.Belief if mode == 'frozen' else MixtureBelief)(model, f.writes(a,a))
        print(mode, flush=True)
        records[mode] = evaluate(model, belief, x, d, reactive, y.reshape(48,3,3,16,15), previous)
    contrasts = {k:np.subtract(v['families'], records['frozen']['scores'][k]['families'])
                 for k,v in records['marginal']['scores'].items()}
    with (OUT/'transfer.json').open('x') as dest:
        json.dump(dict(**records, marginal_minus_frozen=f.C.summarize(contrasts), assignment=assignment.tolist(),
                       design=L.sha(OUT/'transfer.md'), code=L.sha(Path(__file__)), base=L.sha(OUT/'scores.json'),
                       seconds=perf_counter()-start),dest, allow_nan=False)


if __name__ == '__main__':
    main()
