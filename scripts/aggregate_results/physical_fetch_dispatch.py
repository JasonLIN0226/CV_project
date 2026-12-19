"""E4 coordinated release from independent FetchSlide fixtures, development only."""
from itertools import combinations
from time import perf_counter
import json
import numpy as np

from scripts.aggregate_results import physical_fetch_tandem as T

C = T.C
OFFSETS = T.GOAL
PAIRS = np.array(list(combinations(range(8), 2)))
DROP = np.array([[1, 2], [0, 2], [0, 1]])


def order(bank, train, final, tol):
    groups = len(bank['seed'])//8
    rng = np.random.default_rng(5059 if train else 6049)
    slices = np.arange(groups*8).reshape(groups, 1, 8)
    profiles = np.concatenate([rng.random((groups, 6, 8)).argsort(1) for _ in range(4)], axis=1)
    speed = np.random.default_rng(7120 if train else 7130)
    idx = speed.random((groups*4, 8)).argsort(1).repeat(6, axis=0)
    d = 1000*bank['dx'][slices, profiles].reshape(-1, 8, 16)
    ok = ~bank['violation'][slices, profiles].reshape(-1, 8, 16)[:, :, final]
    bins = np.floor(d[:, :, 8]/25).clip(0, 31).astype(int)
    x = (idx*32+np.take_along_axis(bins, idx, axis=1)).astype(np.uint8)
    delta = d[:, :4, None, final]-d[:, None, 4:, final]
    y = (abs(delta[..., None]-OFFSETS)<tol) & (ok[:, :4, None, None] & ok[:, None, 4:, None])
    return x, y.reshape(-1, 16, 5)


class Model:
    def __init__(self, bank, final, tol):
        dx = bank['dx'].reshape(-1, 16)*1000
        good = ~bank['violation'].reshape(-1, 16)[:, final]
        travel = dx[:, final]
        seen = np.floor(dx[:, 8]/25).astype(int).clip(0, 31)
        err = abs(np.arange(32)[:, None]-seen)
        weights = err == err.min(1)[:, None]
        # Optimal contiguous four-level estimator for squared error in response.
        best = np.inf
        for cuts in combinations(np.unique(seen)[1:], 3):
            code = np.searchsorted(cuts, seen, side='right')
            group = code[None] == np.arange(4)[:, None]
            mse = ((travel-travel.mean())**2).sum()-((group @ (travel-travel.mean()))**2/group.sum(1)).sum()
            if mse < best:
                best = mse
                self.code = np.searchsorted(cuts, np.arange(32), side='right')
                compact = group
        w = np.concatenate([weights, np.ones((1, len(travel))), compact])
        w /= w.sum(1, keepdims=True)
        self.center = w @ travel
        goal = travel[:, None]-travel[None, :]
        self.table = np.stack([w @ ((abs(goal-g)<tol)&good[:, None]&good[None, :]) @ w.T
                               for g in OFFSETS], axis=2)
        self.y = np.empty((0, 80))
        self.calls = 0

    def predict(self, mem):
        z = np.full((len(mem), 8), 32)
        z[np.arange(len(mem))[:, None], mem//32] = mem%32
        self.calls += len(mem)
        return self.joint(z)

    def joint(self, z):
        return self.table[z[:, :4, None], z[:, None, 4:]].reshape(-1, 16, 5)

    def compress(self, x):
        state = np.zeros(len(x), np.uint16)
        for t in x.T:
            state |= (self.code[t%32] << (2*(t//32))).astype(np.uint16)
        return ((state[:, None] >> (2*np.arange(8))) & 3)+33


def select(x, model, mode, early):
    copies = 5 if early else 1
    x = x.repeat(copies, axis=0)
    rows = np.arange(len(x))
    mem = x[:, :2]
    for t in x[:, 2:].T:
        choices = np.column_stack([mem, t])[:, DROP]
        if mode == 'value':
            utility = model.predict(choices.reshape(-1, 2)).max(1).reshape(-1, 3, 5)
        else:
            a, b = choices[:, :, 0], choices[:, :, 1]
            travel = np.arange(32)*25.+12.5 if mode == 'distance' else model.center
            delta = np.where(a < 128, 1, -1)*(travel[a%32]-travel[b%32])
            utility = -abs(delta[..., None]-OFFSETS)
            utility[(a//128)==(b//128)] = -1e4
        score = utility[rows, :, rows%5] if early else utility.mean(2)
        mem = choices[rows, score.argmax(1)]
    best = model.predict(mem).argmax(1)
    if early:
        best = best[rows, rows%5].reshape(-1, 5)
    return best, mem


def metrics(y, actions):
    return np.take_along_axis(y, actions[:, None], axis=1).reshape(-1, 24*5).mean(1)


def screen(a, b, final, tol):
    t0 = perf_counter()
    model = Model(a, final, tol)
    x, y = order(b, False, final, tol)
    mat = y.reshape(-1, 24, 16, 5)
    ceiling = mat.max(2).mean(1)
    common = mat.mean(1).max(1)
    ties = (mat == mat.max(2, keepdims=True)).all(1).any(1)
    assert np.array_equal(ties, np.isclose(ceiling, common))
    v = dict(ceiling=ceiling.mean(1), best_common=common.mean(1), state_gain=(ceiling-common).mean(1),
             no_common=(~ties).mean(1))
    calls, seconds, logs = {}, {}, {}
    def save(key, fn):
        t, count = perf_counter(), model.calls
        p, mem = fn()
        seconds[key] = perf_counter()-t
        calls[key] = (model.calls-count)/len(x)
        v[key] = metrics(y, p)
        logs[key] = dict(actions=p.tolist(), records=mem.tolist())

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
    response = (x%32).astype(int)
    for k, value in [('motion', response), ('contact', response>0), ('low', -response),
                     ('center', -abs(response-13)), ('extreme', abs(response-13))]:
        simple(k, C.select_by(value.astype(int)))
    for k, cost in [('first', np.zeros_like(response)), ('low', response), ('high', -response),
                    ('central', abs(response-13))]:
        i = np.column_stack([np.where(x//128==side, cost, 999).argmin(1) for side in [0, 1]])
        simple(k+'_per_side', i)
    save('stream', lambda: (model.joint(model.compress(x)).argmax(1), model.compress(x)-33))
    alt.append('stream')
    for prefix, early in [('late', False), ('early', True)]:
        save(prefix+'_pool', lambda: C.reference(model, x, early))
        for mode in ('value', 'distance', 'calibrated'):
            save(prefix+'_'+mode, lambda: select(x, model, mode, early))
    pair = model.predict(x[:, PAIRS].reshape(-1, 2)).argmax(1).reshape(len(x), len(PAIRS), -1)
    scores = np.take_along_axis(y, pair, axis=1)
    v['history_gain'] = v['full']-v['recent']
    winners = {}
    for pr in ('late', 'early'):
        keys = alt+[pr+'_distance', pr+'_calibrated']
        best = max(keys, key=lambda k: v[k].mean())
        ref = max([pr+'_pool', pr+'_value'], key=lambda k: v[k].mean())
        bound = scores.mean(2).max(1) if pr=='late' else scores.max(1).mean(1)
        upper = v[pr+'_privileged_pair'] = bound.reshape(-1, 24).mean(1)
        assert np.all(upper+1e-10 >= v[ref])
        v[pr+'_gap'] = v[ref]-v[best]
        v[pr+'_headroom'] = upper-v[best]
        v[pr+'_recovery_excess'] = v[ref]-v['recent']-.70*v['history_gain']
        winners[pr] = [ref, best]
    return dict(metrics=C.summarize(v), logs=logs, candidates=winners, calls_per_order=calls, seconds=seconds,
                wall=perf_counter()-t0, code=model.code.tolist())


if __name__=='__main__':
    train, dev = (C.load('patches', s) for s in ('train', 'dev'))
    for final in (11, 8):
        for tol in (50, 25):
            r = screen(train, dev, final, tol)
            keys = ['recent','full','stream','late_gap','early_gap','late_recovery_excess','early_recovery_excess',
                    'late_headroom','early_headroom']
            print(final, tol, r['candidates'], {k:round(100*r['metrics'][k]['mean'],1) for k in keys})
            with (C.OUT / f'dispatch_{final}_{tol}.json').open('x') as f:
                json.dump(dict(source=C.F.sha(__file__), protocol=C.F.sha(C.OUT/'dispatch.md'), **r),
                          f, allow_nan=False)
