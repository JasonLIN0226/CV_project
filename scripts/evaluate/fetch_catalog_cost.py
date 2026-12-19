"""Prospective replay of the existing frozen Fetch catalog controllers."""
import argparse
import ctypes as ct
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from scripts.aggregate_results import fetch_pairing_threshold as original
from scripts.aggregate_results.fetch_pairing import obs, sha
from scripts.evaluate.physical_fetch_gru import Controller

gate = original.gate
ROOT = Path(__file__).resolve().parents[2]
TAG = 'fetch_deploy_cost_20261219'
OUT = ROOT / 'runs' / TAG
WORK = ROOT / 'build' / TAG
SOURCE = Path(__file__).with_name('fetch_catalog_kernel.c')
ORDERS = dict(pickup=.28, offset=.32)
SEEDS = (17, 29, 43)


def manifest():
    paths = [OUT/'protocol.md', Path(__file__), SOURCE, Path(original.__file__),
             Path(gate.__file__), Path(__file__).with_name('physical_fetch_gru.py')]
    paths.extend((ROOT/'scripts/aggregate_results').glob('fetch_pairing*.py'))
    for tag in ORDERS:
        paths.extend([gate.OUT/f'{tag}_panel.json', gate.PROD/f'{tag}.npz'])
        for seed in SEEDS:
            paths.append(gate.PROD/f'{tag}_gru{seed}.pt')
    return {str(p.resolve().relative_to(ROOT)): sha(p) for p in paths}


def kernel():
    lib = WORK/'catalog.so'
    subprocess.run(['cc', '-O3', '-std=c11', '-shared', '-fPIC', str(SOURCE), '-o', str(lib)], check=True)
    fun = ct.CDLL(str(lib)).catalog
    fun.argtypes = [ct.c_void_p, ct.c_size_t] + [ct.c_void_p]*4
    fun.restype = None
    return fun


def rules(t, p):
    dp = [q[:, :, 0] for q in gate.forecast_many(t, p)]
    yield 'dp', dp
    yield 'one_event', gate.look(dp[-1], p)
    yield 'immediate', [dp[-1]]*14
    h = t[:16, :16, 0]
    commit = np.full((32, 32), -1.)
    commit[:16, :16] = .5
    commit[:16, 16:] = h
    for name, rank in original.near_scores(h, p).items():
        before = np.zeros((32, 32))
        before[:16, :16] = rank
        yield name, [before]*6 + [commit]*7 + [dp[-1]]


def bind(fn, x, t, plan):
    rank = np.stack([np.unique(a, return_inverse=True)[1].reshape(32,32)
                     for a in plan]).astype(np.uint16)
    assert rank.shape == (14, 32, 32)
    assert all(z.flags.c_contiguous for z in (x, t, rank))
    assert x.dtype == np.uint8 and x.shape == (len(x), 16)
    assert t.shape == (17, 17, 1) and t.dtype == np.float64
    a = np.empty(len(x), np.uint8)
    m = np.empty((len(x), 2), np.uint8)
    def run():
        fn(x.ctypes.data, len(x), rank.ctypes.data, t.ctypes.data, a.ctypes.data, m.ctypes.data)
        return a, m
    return run


def recurrent(tag, seed, x):
    net = Controller(4)
    net.load_state_dict(torch.load(gate.PROD/f'{tag}_gru{seed}.pt', map_location='cpu', weights_only=True))
    net.eval()
    data = torch.from_numpy(x)
    def run():
        state, scores = net.predict(data)
        return scores.reshape(len(x), 64).argmax(1).numpy(), state.numpy()
    return run


def predictions(fn, tag, x, t, p, dev=None):
    def pick(m):
        return gate.combine(m, t)[:, :, 0].argmax(1)
    result = {'full': pick(x), 'fifo': pick(x[:, -2:]), 'empty': pick(x[:, :0])}
    result['recent'] = result['empty'].copy()
    rng = np.random.default_rng(77114)
    z = x[:, :2].copy()
    for j in range(2, 16):
        d = rng.integers(j+1, size=len(z))
        i = d < 2
        z[i, d[i]] = x[i, j]
    result['reservoir'] = pick(z)
    for name, plan in rules(t, p):
        a, m = bind(fn, x, t, plan)()
        expected = gate.retain(x, plan)
        np.testing.assert_array_equal(m, expected)
        np.testing.assert_array_equal(a, pick(expected))
        if name in ('peak', 'coverage', 'utility'):
            r = original.near_scores(t[:16, :16, 0], p)[name]
            np.testing.assert_array_equal(m, original.keep(x, t, r))
        result[name] = a
    for seed in SEEDS:
        a, m = recurrent(tag, seed, x)()
        assert m.shape == (len(x), 2) and m.dtype == np.uint8
        if dev is not None:
            with np.load(gate.PROD/f'{tag}_gru{seed}.npz') as check:
                np.testing.assert_array_equal(a, check['pick'].ravel())
                np.testing.assert_array_equal(m, check['word'])
        result[f'gru{seed}'] = a
    if dev is not None:
        np.testing.assert_array_equal(result['immediate'], dev['max_now'].ravel())
        for name in ('full', 'fifo', 'empty', 'one_event', 'reservoir', 'dp'):
            np.testing.assert_array_equal(result[name], dev['ref' if name=='dp' else name].ravel())
    return result


def timing(fn, tag, x, t, p, batch):
    random = np.random.default_rng(55101+batch)
    samples = {}
    for block in range(42):
        b = x[random.choice(len(x), batch, replace=False)].copy()
        calls = {name: bind(fn, b, t, v) for name, v in rules(t, p)}
        calls['gru'] = recurrent(tag, SEEDS[block % 3], b)
        for k in random.permutation(list(calls)):
            run = calls[k]
            run()
            n = 4 if k == 'gru' else 100
            tic = perf_counter_ns()
            for _ in range(n):
                run()
            elapsed = (perf_counter_ns() - tic)/(n*batch*1e3)
            if block >= 3:
                samples.setdefault(str(k), []).append(elapsed)
    ix = random.integers(39, size=(10000, 39))
    med = {k: np.median(v) for k, v in samples.items()}
    boot = {k: np.median(np.array(v)[ix], axis=1) for k, v in samples.items()}
    ratios = {k: [med['dp']/med[k], *np.quantile(boot['dp']/boot[k], [.025,.975])]
              for k in samples}
    return dict(median_us_per_order=med, dp_over_method=ratios, blocks=samples)


def fresh():
    receipt = json.loads((WORK/'physical_receipt.json').read_text())
    assert receipt['physical_checks_passed'] and receipt['sha256'] == sha(WORK/'bank.npz')
    assert receipt['protocol'] == sha(OUT/'protocol.md')
    with np.load(WORK/'bank.npz') as f:
        np.testing.assert_array_equal(f['seed'], np.arange(81500,81564))
        df = f['trace'][..., -1, 3:9]-f['history'][:, None, None, -1, 3:9]
        np.testing.assert_array_equal(df[..., 3:], f['delta'])
        valid = f['contact'][..., 0] & ~f['violation']
        features = obs(f)
    return df, valid, features


def score(fn, tag, df, valid, features, t, p):
    a = json.loads((gate.OUT/f'{tag}_panel.json').read_text())
    np.testing.assert_array_equal(a['model'], t)
    np.testing.assert_array_equal(a['probabilities'], p)
    sensor = (features-a['shift'])/a['scale']
    symbol = ((sensor[...,None,:]-a['center'])**2).sum(-1).argmin(-1)
    order = np.random.default_rng(190812).random((64,128,2,16)).argsort(-1)[...,:8]
    codes = np.take_along_axis(symbol[:, None], order, axis=3)
    x = (codes.reshape(-1,16)+16*np.arange(16)).astype(np.uint8)
    actions = predictions(fn, tag, x, t, p)
    hit = valid & (abs(df[...,0]-ORDERS[tag]) <= .03) & (abs(df[...,3]-.17) <= .03)
    outcomes = hit[np.arange(64)[:,None,None,None],
                   order[:,:,0,:,None], order[:,:,1,None,:]].reshape(len(x),64)
    by_fixture = {k: outcomes[np.arange(len(x)), a].reshape(64,128).mean(1)
                  for k,a in actions.items()}
    by_fixture['state'] = outcomes.max(1).reshape(64,128).mean(1)
    by_fixture['gru'] = np.mean([by_fixture[f'gru{s}'] for s in SEEDS], axis=0)
    ix = np.random.default_rng(290812).integers(64, size=(20000,64))
    def ci(v):
        return [v.mean()*100, *np.quantile(100*v[ix].mean(1), [.025,.975])]
    result = {k: dict(success=ci(v), dp_minus=ci(by_fixture['dp']-v),
                      regret=ci(by_fixture['state']-v), fixture_rates=v.tolist())
              for k,v in by_fixture.items()}
    with (OUT/f'{tag}_actions.npz').open('xb') as f:
        np.savez_compressed(f, x=x, order=order, outcomes=outcomes, **actions)
    return result


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=('dry', 'lock', 'replay'))
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lock = OUT/'lock.json'
    WORK.mkdir(exist_ok=True, parents=True)
    fn = kernel()
    files = manifest()
    if args.stage == 'replay':
        assert files == json.loads(lock.read_text())['files']
        bank = fresh()
    result = {}
    for tag in ORDERS:
        with np.load(gate.PROD/f'{tag}.npz') as f:
            x,t,p = f['x'], f['t'], f['p']
            if args.stage == 'replay':
                result[tag] = score(fn, tag, *bank, t, p)
                print(tag, {k: [round(u, 3) for u in a['dp_minus']] for k,a in result[tag].items()})
            else:
                actions = predictions(fn, tag, x, t, p, dev=f)
                print(tag, 'verified', len(x), 'trajectories for', len(actions), 'policies')
                if args.stage == 'lock':
                    result[tag] = {str(n): timing(fn, tag, x, t, p, n) for n in (1,128)}
    if args.stage != 'dry':
        assert manifest() == files
        dest = lock if args.stage == 'lock' else OUT/'results.json'
        with dest.open('x') as f:
            json.dump(dict(files=files, results=result, torch=torch.__version__, numpy=np.__version__,
                           platform=platform.platform()), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
