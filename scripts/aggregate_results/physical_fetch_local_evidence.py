"""Do exact measured responses transfer to other launch amplitudes?"""
import json
from time import perf_counter
from itertools import combinations
import numpy as np

from scripts.aggregate_results import physical_fetch_load as L

C = L.C
F = C.F
DROP = np.array([[1, 2], [0, 2], [0, 1]])


def samples(a, bank, lateral, n):
    bins, _, y = L.inputs(a, bank, lateral)
    ids = bank['sequence'][:, :n].repeat(9, axis=0)
    return (ids*16+np.take_along_axis(bins, ids, 1)).astype(np.uint8), y


class Local(L.Forecast):
    def __init__(self, bins, y):
        super().__init__(bins//2*2, y)
        self.error = self.error[np.arange(256)//2*2]
        self.prior = y.mean(0)
        self.observed = np.empty((256, 15))
        for i in range(256):
            j = i//16
            match = bins[:, j] == i%16
            if not match.any():
                match = bins[:, j]//2 == i%16//2
            self.observed[i] = y[match, j].mean(0)
        self.gains = np.maximum(0., self.observed-self.prior.max(0))

    def predict(self, tokens):
        v = super().predict(tokens)
        if tokens.shape[1]:
            v[np.arange(len(tokens))[:, None], tokens//16] = self.observed[tokens]
        return v


def choose(x, model, method):
    n = len(x)
    mem = x[:, :2]
    rows = np.arange(n)
    for tok in x[:, 2:].T:
        pool = np.column_stack([mem, tok])
        choices = pool[:, DROP]
        if method == 'coverage':
            score = model.gains[choices].max(2).mean(2)
        else:
            pred = model.predict(choices.reshape(-1, 2)).reshape(n, 3, 16, 15)
            if method == 'project':
                current = model.predict(pool)
                score = np.take_along_axis(current, pred.argmax(2), axis=1).mean(2)
            elif method == 'value':
                score = pred.max(2).mean(2)
            else:
                raise ValueError(method)
        mem = choices[rows, score.argmax(1)]
    return mem


def brier(estimate, y, x):
    error = ((estimate-y)**2).mean(2)
    measured = np.zeros_like(error, dtype=bool)
    measured[np.arange(len(x))[:, None], x//16] = True
    return {key:error[mask].reshape(len(y)//9, -1).mean(1)
            for key, mask in [('probed', measured), ('unprobed', ~measured)] if mask.any()}


def screen(a, b, n, lateral, shared):
    bins, _, yt = L.inputs(a, a, lateral)
    x, y = samples(a, b, lateral, n)
    original = L.Forecast(bins, yt)
    model = Local(bins, yt)
    v, logs = {}, {}
    def save(k, action, mem, start, calls):
        v[k] = np.take_along_axis(y, action[:, None], 1).reshape(-1, 9*15).mean(1)
        logs[k] = dict(seconds=perf_counter()-start, calls_per_order=(model.calls-calls)/len(x),
                       choices=action.tolist(), memory=mem.tolist() if k not in ('full', 'original') else None)
    for k, m in [('original', original), ('full', model)]:
        t, count = perf_counter(), model.calls
        p = m.predict(x)
        save(k, p.argmax(1), x, t, count)
        if m is original:
            logs[k]['calls_per_order'] = 1
        v.update({k+'_'+u:q for u, q in brier(p, y, x).items()})
    simple = C.simple(x)
    del simple['motion'], simple['contact']
    simple.update(high_octile=C.select_by((x.astype(int)%16)//2),
                  central=C.select_by(-abs(x.astype(int)//16-8)),
                  single_gain=C.select_by(model.gains[x].mean(2)),
                  recent=np.empty((len(x), 0), int))
    for k, idx in simple.items():
        t, count = perf_counter(), model.calls
        mem = np.take_along_axis(x, idx, axis=1)
        save(k, model.predict(mem).argmax(1), mem, t, count)
    for k in ('coverage', 'value', 'project'):
        t, count = perf_counter(), model.calls
        mem = choose(x, model, k)
        save('goal_cover' if k=='coverage' else k, model.predict(mem).argmax(1), mem, t, count)
    v['belief'] = shared
    pairs = np.array(list(combinations(range(n), 2)))
    picks = model.predict(x[:, pairs].reshape(-1, 2)).argmax(1).reshape(len(x), -1, 15)
    achieved = np.take_along_axis(y, picks, axis=1)
    v['privileged_pair'] = achieved.mean(2).max(1).reshape(-1, 9).mean(1)
    best = max([*simple, 'belief', 'goal_cover'], key=lambda k:v[k].mean())
    for k in ['value', 'project']:
        assert np.all(v['privileged_pair'] >= v[k]-1e-10)
        v[k+'_lead'] = v[k]-v[best]
        v[k+'_excess'] = v[k]-.7*v['full']-.3*v['recent']
    v['headroom'] = v['privileged_pair']-v[best]
    v['history_gain'] = v['full']-v['recent']
    v['new_minus_original'] = v['full']-v['original']
    return dict(metrics=C.summarize(v), best=best, logs=logs)


def run():
    a, b = (L.data(split) for split in ('train', 'dev'))
    bins, xx, yy = L.inputs(a, a, False)
    model = L.Forecast(bins, yy)
    dictionary = L.projected(xx, model, yy)
    total = {}
    for n in (8, 4, 16):
        x, y = samples(a, b, False, n)
        act, state = L.belief(model, dictionary, x)
        shared = np.take_along_axis(y, act[:, None], 1).reshape(-1, 9*15).mean(1)
        out = {}
        for label in ('both', 'axial'):
            r = out[label] = screen(a, b, n, label=='both', shared)
            print(n, label, r['best'], {k:round(r['metrics'][k]['mean']*100, 2) for k in
                  ('full','original','project','value','goal_cover','single_gain','project_lead','headroom')}, flush=True)
        one, two = out['both']['metrics'], out['axial']['metrics']
        delta = {k:np.subtract(s['families'], two[k]['families']) for k,s in one.items() if k in
                 ['recent','full','project','original','original_probed','original_unprobed','full_probed','full_unprobed']}
        if n<16:
            np.testing.assert_allclose(delta['full_unprobed'], 0)
        total[n] = dict(**out, side_effect=C.summarize(delta), belief_actions=act.tolist(), addresses=state.tolist())
    with (C.OUT/'local_evidence.json').open('x') as f:
        json.dump(dict(results=total, source=F.sha(__file__), protocol=F.sha(C.OUT/'local_evidence.md')),
                  f, allow_nan=False)


if __name__ == '__main__':
    run()
