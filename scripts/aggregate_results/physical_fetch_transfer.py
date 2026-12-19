"""Out-of-support middle patch with frozen training data, fits and action rules."""
import json
from pathlib import Path
import numpy as np

from scripts.aggregate_results import physical_fetch_local_evidence as E
from scripts.evaluate import physical_fetch_gru as G

C, L, F = E.C, E.L, E.F
ORDER = ('in_range', 'smooth', 'rough')


def read():
    meta = json.loads((C.OUT/'transfer_banks.json').read_text())
    src = [F.ROOT/f'scripts/evaluate/physical_fetch_{name}.py' for name in ('transfer','load','patches','launch')]
    assert meta['sources'] == [F.sha(p) for p in [*src, C.OUT/'transfer.md']]
    goals = json.loads((C.OUT/'load_train.json').read_text())['goals']
    out = {}
    for view in ORDER:
        path = F.WORK/f'transfer_{view}.npz'
        assert meta['banks'][view]==F.sha(path)
        bank = out[view] = dict(np.load(path))
        assert np.all(bank['recent']==bank['history'][:, None, -1])
        delta = bank['end'][..., :3]-bank['recent'][:, :, None, 3:]
        np.testing.assert_array_equal(delta[..., 0], bank['dx'])
        d = np.linalg.norm(delta[..., None, :]-goals, axis=-1)
        np.testing.assert_array_equal(d, bank['distance'])
        np.testing.assert_array_equal((d<.05)&~bank['violation'][..., None], bank['success'])
        assert np.all(bank['mu'].reshape(-1, 3, 3, 3) == bank['mu'][:, ::3, None])
        lo, hi = meta['ranges'][view]
        assert ((bank['mu'][..., 1] >= lo)&(bank['mu'][..., 1] <= hi)).all()
        if view != ORDER[0]:
            anchor = out[ORDER[0]]
            for key in ('history', 'state', 'recent', 'sequence', 'seed', 'insert'):
                np.testing.assert_array_equal(bank[key], anchor[key])
            np.testing.assert_array_equal(bank['mu'][..., [0, 2]], anchor['mu'][..., [0, 2]])
            q = np.log(bank['mu'][..., 1]/lo)/np.log(hi/lo)
            np.testing.assert_allclose(q, np.log(anchor['mu'][..., 1]/.03)/np.log(.25/.03), atol=1.e-13)
    return out


def score(y, p):
    return np.take_along_axis(y, p[:, None], axis=1).reshape(-1, 9*15).mean(1)


def run():
    train, old = L.data('train'), L.data('dev')
    banks = read()
    for b in (train, old):
        assert not np.intersect1d(b['seed'], banks[ORDER[0]]['seed']).size
    _, x, y = L.inputs(train, train, True)
    az, ax, ay = L.inputs(train, train, False)
    model = L.Forecast(az, ay)
    code = L.projected(ax, model, ay)
    joined = np.concatenate([E.samples(train, b, True, 8)[0] for b in (old, *banks.values())])
    fits = {}
    for seed in (17, 29, 43):
        fit = G.fit(x, y, joined, seed=seed)
        fits[seed] = dict(params=fit['parameter_count'], epochs=fit['epochs'],
                          train_time=fit['train_seconds'], eval_time=fit['inference_seconds'],
                          decisions=np.split(fit['decisions'], 4), state=np.split(fit['state'], 4))
    results, means = {}, {}
    for i, (k, b) in enumerate([('old', old), *banks.items()]):
        u, z = E.samples(train, b, False, 8)
        p, addr = L.belief(model, code, u)
        receipt = E.screen(train, b, 8, True, score(z, p))
        values = {key:np.array(row['families']) for key, row in receipt['metrics'].items()}
        values.update(L.factors(b['success']))
        for seed, fit in fits.items():
            values[f'gru_{seed}'] = score(z, fit['decisions'][i])
        values['gru'] = np.mean([values[f'gru_{s}'] for s in fits], axis=0)
        alt = [receipt['best'], 'gru']
        best = max(alt, key=lambda s:values[s].mean())
        values['over_control'] = values['project']-values[best]
        values['over_coverage'] = values['project']-values['goal_cover']
        values['over_gru'] = values['project']-values['gru']
        if k=='old':
            archive = json.loads((C.OUT/'local_evidence.json').read_text())['results']['8']['both']
            for key, row in archive['metrics'].items():
                np.testing.assert_allclose(row['families'], values[key], atol=1.e-12, rtol=0)
            for key, row in archive['logs'].items():
                np.testing.assert_array_equal(row['choices'], receipt['logs'][key]['choices'])
        results[k] = dict(best=best, metrics=C.summarize(values), decisions=receipt['logs'],
                          belief_actions=p.tolist(), belief_state=addr.tolist())
        means[k] = values
        keys = ('recent','full','project','goal_cover','gru','over_control','joint_gain','mass_gain','track_gain')
        print(k, best, {s:round(100*values[s].mean(), 2) for s in keys}, flush=True)
    changes = {}
    for k in ORDER[1:]:
        keys = ('recent','full','project','goal_cover','gru','history_gain','over_coverage','mass_gain','track_gain')
        diff = {s:means[k][s]-means['in_range'][s] for s in keys}
        changes[k] = C.summarize(diff)
    for fit in fits.values():
        for key in ('state','decisions'):
            fit[key] = [part.tolist() for part in fit[key]]
    receipt = dict(results=results, changes=changes, fits=fits, order=['old', *ORDER],
                   code=[F.sha(p) for p in (__file__, E.__file__, L.__file__, G.__file__)],
                   protocol=F.sha(C.OUT/'transfer.md'), banks=F.sha(C.OUT/'transfer_banks.json'))
    with (C.OUT/'transfer_results.json').open('x') as f:
        json.dump(receipt, f, allow_nan=False)


if __name__ == '__main__':
    run()
