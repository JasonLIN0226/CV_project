"""Measure the value of knowing a puck's mass distribution and the track separately."""
from itertools import combinations
import json
from time import perf_counter
import numpy as np

from scripts.aggregate_results import physical_fetch_filter_belief as B
C = B.C
F = C.F


def data(split):
    bank = F.WORK / f'load_{split}.npz'
    meta = json.loads((C.OUT/f'load_{split}.json').read_text())
    files = [F.ROOT / ('scripts/evaluate/physical_fetch_'+s+'.py') for s in ('load', 'patches', 'launch')]
    assert meta['hashes'] == [F.sha(p) for p in [bank, *files, C.OUT/'load.md']]
    raw = dict(np.load(bank))
    assert np.all(raw['history'][:, None, -1] == raw['recent'])
    assert np.all(raw['mu'].reshape(-1, 3, 3, 3) == raw['mu'][:, ::3, None])
    assert np.all(raw['insert'] == np.tile([-.016, 0., .016], 3))
    vec = raw['end'][..., :3]-raw['recent'][:, :, None, 3:]
    np.testing.assert_array_equal(vec[..., 0], raw['dx'])
    d = np.linalg.norm(vec[..., None, :]-meta['goals'], axis=-1)
    np.testing.assert_array_equal(d, raw['distance'])
    np.testing.assert_array_equal((d < .05) & ~raw['violation'][..., None], raw['success'])
    return raw


def factors(y):
    g = len(y)
    values = {}
    group = y.reshape(g, 3, 3, 16, -1).astype(float)
    for k, z in [('joint', y[:, None].astype(float)), ('mass', group), ('track', group.swapaxes(1, 2))]:
        peak = z.max(3)
        common = z.mean(2).max(2)
        gap = peak.mean(2)-common
        tied = (z == peak[:, :, :, None]).all(2).any(2)
        assert np.array_equal(tied, np.isclose(gap, 0))
        values[k+'_gain'] = gap.mean((1, 2))
        values[k+'_no_common'] = (~tied).mean((1, 2))
        values[k+'_changed'] = (z != z[:, :, :1]).any(2).mean((1, 2, 3))
    return dict(**values, best_common=y.mean(1).max(1).mean(1), ceiling=y.max(2).mean((1, 2)))


def inputs(a, bank, lateral):
    edges = np.quantile(a['dx'].reshape(-1, 16), np.arange(1, 8)/8, axis=0)
    long = (bank['dx'].reshape(-1, 1, 16) >= edges).sum(1)
    side = (bank['end'][..., 1] >= bank['recent'][:, :, None, 4]).reshape(-1, 16)
    bins = 2*long+int(lateral)*side
    ids = bank['sequence'][:, :8].repeat(9, axis=0)
    x = (16*ids+np.take_along_axis(bins, ids, axis=1)).astype(np.uint8)
    y = bank['success'].reshape(-1, 16, 15)
    return bins, x, y


class Forecast(C.Model):
    def __init__(self, bins, y):
        tok = np.arange(256)
        v = bins[:, tok//16].T
        self.error = ((v//2-(tok[:, None]%16)//2)**2+(v%2 != tok[:, None]%2)).astype(np.int16)
        self.y = y.astype(float).reshape(len(y), -1)
        self.calls = 0


def projected(x, model, y):
    # Shared codebook, first 256 nonzero states are the one-probe posteriors.
    count = 16384
    rng = np.random.default_rng(17)
    code = np.zeros((count, len(y)), np.int16)
    code[1:257] = model.error
    rows = rng.integers(0, len(y), count-257)
    length = rng.integers(2, 9, len(rows))
    for j in range(8):
        code[257:] += model.error[x[rows, j]]*(length[:, None]>j)
    roots = np.empty_like(code, dtype=np.float32)
    for i in range(0, len(code), 256):
        roots[i:i+256] = B.root_mass(code[i:i+256])
    return code, roots


def belief(model, bank, x):
    code, roots = bank
    state = np.zeros(len(x), np.uint16)
    for t in x.T:
        z = state.astype(int)*256+t
        key, back = np.unique(z, return_inverse=True)
        post = B.root_mass(code[key//256]+model.error[key%256])
        address = (post.astype(np.float32) @ roots.T).argmax(1)
        state = address[back].astype(np.uint16)
    w = B.root_mass(code[state])**2
    p = (w @ model.y).reshape(len(x), 16, -1)
    return p.argmax(1), state


def experiment(a, b, lateral):
    assert not np.intersect1d(a['seed'], b['seed']).size
    scores = factors(b['success'])
    bins, train_x, train_y = inputs(a, a, lateral)
    _, x, y = inputs(a, b, lateral)
    model = Forecast(bins, train_y)
    logs = {}
    def evaluate(k, action):
        count, t = model.calls, perf_counter()
        p, mem = action()
        scores[k] = np.take_along_axis(y, p[:, None], 1).reshape(len(b['seed']), -1).mean(1)
        logs[k] = dict(seconds=perf_counter()-t, calls_per_request=(model.calls-count)/len(mem),
                       decisions=p.tolist(), memory=mem.tolist(), bytes=mem.nbytes//len(mem))
    def replay(tokens):
        return model.predict(tokens).argmax(1), tokens
    evaluate('recent', lambda: replay(x[:, :0]))
    evaluate('full', lambda: replay(x))
    baselines = C.simple(x)
    # Sign and speed-specific octile are not an absolute amount of movement.
    # A physical trigger is saturated because all probes move the puck.
    baselines['contact'] = baselines['first']
    del baselines['motion']
    baselines['high_octile'] = C.select_by((x.astype(int)%16)//2)
    baselines['span'] = C.select_by(abs((x//16).astype(int)-7.5))
    baselines['central'] = C.select_by(-abs((x//16).astype(int)-8))
    for k, i in baselines.items():
        evaluate(k, lambda: replay(np.take_along_axis(x, i, axis=1)))
    for k, early in [('causal', False), ('hindsight', True)]:
        evaluate(k, lambda: C.reference(model, x, early))
    t = perf_counter()
    lookup = projected(train_x, model, train_y)
    setup = perf_counter()-t
    evaluate('belief', lambda: belief(model, lookup, x))
    logs['belief'].update(setup_seconds=setup, shared_bytes=sum(v.nbytes for v in lookup), calls_per_request=1)
    pair = np.array(list(combinations(range(8), 2)))
    actions = model.predict(x[:, pair].reshape(-1, 2)).argmax(1).reshape(len(x), 28, 15)
    res = np.take_along_axis(y, actions, axis=1)
    scores['privileged_pair'] = res.mean(2).max(1).reshape(-1, 9).mean(1)
    scores['privileged_per_goal'] = res.max(1).reshape(len(b['seed']), -1).mean(1)
    assert np.all(scores['causal']<=scores['privileged_pair']+1e-9)
    best = max([*baselines, 'recent', 'belief'], key=lambda k: scores[k].mean())
    scores['history_gain'] = scores['full']-scores['recent']
    scores['reference_gain'] = scores['causal']-scores['recent']
    scores['recovery_excess'] = scores['reference_gain']-.7*scores['history_gain']
    scores['lead'] = scores['causal']-scores[best]
    scores['headroom'] = scores['privileged_pair']-scores[best]
    return dict(metrics=C.summarize(scores), logs=logs, best=best,
                min_motion=float(min(a['dx'].min(), b['dx'].min())))


if __name__ == '__main__':
    a, b = (data(s) for s in ('train', 'dev'))
    results = {}
    for name in ('both', 'axial'):
        r = results[name] = experiment(a, b, name=='both')
        keys = ['mass_gain','track_gain','joint_gain','ceiling','recent','full','causal','belief','lead','headroom']
        print(name, r['best'], {k:round(r['metrics'][k]['mean']*100, 2) for k in keys}, flush=True)
    v = {k:np.subtract(results['both']['metrics'][k]['families'], results['axial']['metrics'][k]['families'])
         for k in ('recent', 'full', 'causal', 'hindsight', 'belief', 'privileged_pair')}
    with (C.OUT/'load_controls.json').open('x') as f:
        json.dump(dict(results=results, side_effect=C.summarize(v), source=F.sha(__file__),
                       protocol=F.sha(C.OUT/'load.md')), f, allow_nan=False)
