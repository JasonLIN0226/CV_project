"""Control information quality at individual contacts in the dispatch screen."""
from itertools import combinations
import json
from time import perf_counter
import numpy as np

from scripts.aggregate_results import physical_fetch_dispatch as D

C = D.C
PROBES = np.array([4, 10])


def order(a, b, train, tol, condition):
    bank = a if train else b
    x, y = D.order(bank, train, 11, tol)
    groups = len(bank['seed'])//8
    idx = x//32
    rng = np.random.default_rng(5059 if train else 6049)
    family = np.arange(groups*8).reshape(groups, 1, 8)
    siblings = np.concatenate([rng.random((groups, 6, 8)).argsort(1) for _ in range(4)], axis=1)
    speed = np.random.default_rng(8230 if train else 8240).integers(2, size=(groups*4, 8)).repeat(6, axis=0)
    if condition != 'mixed':
        speed[:] = int(condition == 'strong')
    dx = bank['dx'][family, siblings].reshape(-1, 8, 16)
    travel = np.take_along_axis(dx, PROBES[speed, None], axis=2)
    edges = np.quantile(a['dx'].reshape(-1, 16)[:, PROBES], np.arange(1, 16)/16, axis=0)
    obs = 16*speed+(travel>=edges.T[speed]).sum(2)
    return (32*idx+np.take_along_axis(obs, idx, 1)).astype(np.uint8), y


def compact(means, freq):
    idx = np.argsort(means)
    best = np.inf
    for cuts in combinations(np.flatnonzero(np.diff(means[idx]))+1, 3):
        code = np.searchsorted(cuts, np.arange(len(idx)), side='right')
        z = np.zeros_like(code)
        z[idx] = code
        w = (z[None] == np.arange(4)[:, None])*freq
        if np.min(w.sum(1)) == 0:
            continue
        value = -(w @ means)**2/w.sum(1)
        if value.sum() < best:
            best = value.sum()
            winner = z
    return winner


class Variable(D.Model):
    def __init__(self, a, tol, condition):
        from sklearn.cluster import KMeans
        dx = a['dx'].reshape(-1, 16)*1000
        assert not a['violation'][:, :, 11].any()
        travel = dx[:, 11]
        probe = dx[:, PROBES]
        edges = np.quantile(probe, np.arange(1, 16)/16, axis=0)
        obs = (probe[:, None]>=edges).sum(1)+16*np.arange(2)
        membership = (obs[None]==np.arange(32)[:, None, None]).any(2)
        freq = membership.sum(1)
        w = membership / freq[:, None]
        self.raw = (w @ probe)[np.arange(32), np.arange(32)//16]
        if condition != 'mixed':
            freq[16:] = 0 if condition == 'weak' else freq[16:]
            freq[:16] = 0 if condition == 'strong' else freq[:16]
        self.code = compact(w @ travel, freq)
        cdf = w @ (travel[:, None]<=np.arange(100, 800, 5))
        self.dist = KMeans(4, random_state=6234, n_init=20).fit(cdf, sample_weight=freq).labels_
        def compress(code):
            group = (code[None] == np.arange(4)[:, None])*freq
            return (group/group.sum(1)[:, None]) @ w
        w = np.concatenate([w, np.ones((1, len(travel)))/len(travel), compress(self.code), compress(self.dist)])
        self.center = w @ travel
        self.var = w @ (travel**2)-self.center**2
        delta = travel[:, None]-travel[None]
        self.table = np.stack([w @ (abs(delta-g)<tol) @ w.T for g in D.OFFSETS], axis=2)
        self.y = np.empty((0, 80))
        self.calls = 0


def select(x, model, known, method):
    copies = 5 if known else 1
    x = x.repeat(copies, axis=0)
    rows = np.arange(len(x))
    mem = x[:, :2]
    for t in x[:, 2:].T:
        choices = np.column_stack([mem, t])[:, D.DROP]
        a, b = choices[:, :, 0], choices[:, :, 1]
        travel = model.raw if method == 'raw' else model.center
        delta = np.where(a < 128, 1, -1)*(travel[a%32]-travel[b%32])
        err = abs(delta[..., None]-D.OFFSETS)
        if method=='expected_mse':
            err = err**2+model.var[a%32, None]+model.var[b%32, None]
        err[(a//128)==(b//128)] = 1.e9
        score = err[rows, :, rows%5] if known else err.mean(2)
        mem = choices[rows, score.argmin(1)]
    best = model.predict(mem).argmax(1)
    if known:
        best = best[rows, rows%5].reshape(-1, 5)
    return best, mem


def screen(a, b, tol, condition):
    before = perf_counter()
    model = Variable(a, tol, condition)
    x, y = order(a, b, False, tol, condition)
    mat = y.reshape(-1, 24, 16, 5)
    ceiling = mat.max(2).mean(1)
    common = mat.mean(1).max(1)
    ties = (mat == mat.max(2, keepdims=True)).all(1).any(1)
    assert np.array_equal(ties, np.isclose(ceiling, common))
    v = dict(ceiling=ceiling.mean(1), best_common=common.mean(1), state_gain=(ceiling-common).mean(1),
             no_common=(~ties).mean(1))
    logs = {}
    def save(key, fn):
        t, count = perf_counter(), model.calls
        p, mem = fn()
        v[key] = D.metrics(y, p)
        logs[key] = dict(actions=p.tolist(), records=mem.tolist(), seconds=perf_counter()-t,
                         calls_per_order=(model.calls-count)/len(x))

    def replay(z):
        return model.predict(z).argmax(1), z
    save('recent', lambda: replay(x[:, :0]))
    save('full', lambda: replay(x))
    alt = ['best_common']
    def simple(key, idx):
        save(key, lambda: replay(np.take_along_axis(x, idx, axis=1)))
        alt.append(key)

    basic = C.simple(x)
    for k in ('fifo', 'first', 'coverage', 'random'):
        simple(k, basic[k])
    response = model.raw[x%32]
    for k, value in [('motion', response), ('contact', response>0), ('strong', x%32>=16),
                     ('low', -response), ('center', -abs(model.center[x%32]-390)),
                     ('reliable', -model.var[x%32])]:
        simple(k, C.select_by(value.astype(float)))
        i = np.column_stack([np.where(x//128==s, -value.astype(float), 1.e10).argmin(1) for s in [0, 1]])
        simple(k+'_per_side', i)
    for name, code, offset in [('scalar', model.code, 33), ('cdf', model.dist, 37)]:
        def stream():
            state = np.zeros(len(x), np.uint16)
            for t in x.T:
                state |= (code[t%32] << (2*(t//32))).astype(np.uint16)
            z = ((state[:, None] >> (2*np.arange(8))) & 3)
            return model.joint(z+offset).argmax(1), z
        save(name, stream)
        alt.append(name)
    for prefix, early in [('late', False), ('early', True)]:
        save(prefix+'_pool', lambda: C.reference(model, x, early))
        save(prefix+'_value', lambda: D.select(x, model, 'value', early))
        for mode in ('raw', 'calibrated', 'expected_mse'):
            save(prefix+'_'+mode, lambda: select(x, model, early, mode))
    pair = model.predict(x[:, D.PAIRS].reshape(-1, 2)).argmax(1).reshape(len(x), len(D.PAIRS), -1)
    scores = np.take_along_axis(y, pair, axis=1)
    v['history_gain'] = v['full']-v['recent']
    winners = {}
    for pr in ('late', 'early'):
        keys = alt+[pr+'_raw', pr+'_calibrated', pr+'_expected_mse']
        best = max(keys, key=lambda k: v[k].mean())
        ref = max([pr+'_pool', pr+'_value'], key=lambda k: v[k].mean())
        bound = scores.mean(2).max(1) if pr=='late' else scores.max(1).mean(1)
        upper = v[pr+'_privileged_pair'] = bound.reshape(-1, 24).mean(1)
        assert np.all(upper+1e-10 >= v[ref])
        v[pr+'_gap'] = v[ref]-v[best]
        v[pr+'_headroom'] = upper-v[best]
        v[pr+'_recovery_excess'] = v[ref]-v['recent']-.70*v['history_gain']
        winners[pr] = [ref, best]
    return dict(metrics=C.summarize(v), logs=logs, candidates=winners, wall=perf_counter()-before,
                code=model.code.tolist(), dist=model.dist.tolist())


if __name__=='__main__':
    train, dev = (C.load('patches', s) for s in ('train', 'dev'))
    for cond in ('mixed', 'weak', 'strong'):
        for tol in (50, 25):
            r = screen(train, dev, tol, cond)
            keys = ['recent','full','scalar','cdf','late_gap','early_gap','early_recovery_excess']
            print(cond, tol, r['candidates'], {k:round(100*r['metrics'][k]['mean'],1) for k in keys})
            with (C.OUT / f'variable_{cond}_{tol}.json').open('x') as f:
                json.dump(dict(source=C.F.sha(__file__), protocol=C.F.sha(C.OUT/'variable.md'), **r),
                          f, allow_nan=False)
