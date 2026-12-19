"""Evaluate the value of retaining track calibration once feedback from a moving puck is available."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.aggregate_results import physical_fetch_controls as C
from scripts.aggregate_results import physical_fetch_load as load
from scripts.evaluate import fetch_extension as X
from scripts.evaluate import physical_fetch_servo_fit as fit

OUT, BUILD, S, L = X.OUT, X.BUILD, X.S, X.L
DROP = np.array([[1, 2], [0, 2], [0, 1]])
PAIRS = np.array(list(combinations(range(8), 2)))
PARAMS = list(product((False, True), (.125, .5, 1.3), (0., .125, .5, 2., 8.)))


def writes(a, x):
    edges = np.quantile(a['dx'].reshape(-1, 16), np.arange(1, 8)/8, axis=0)
    ids = X.probe_ids(x['sequence'])
    if 'probes' in x:
        np.testing.assert_array_equal(x['ids'], ids)
        end = x['probes'][..., -1, 3:6]
    else:
        end = np.take_along_axis(x['end'][..., :3], ids[:, None, :, None], 2)
    raw = end - x['recent'][:, :, None, 3:]
    assert (raw[..., 0] > 0).all()
    octiles = (raw[None, ..., 0] >= edges[:, ids][:, :, None]).sum(0)
    tokens = (16*ids[:, None] + 2*octiles + (raw[..., 1] >= 0)).astype(np.uint8)
    return tokens.reshape(-1, 8)


def posterior(cost):
    weights = np.exp(-(cost-cost.min(1, keepdims=True)))
    return weights/weights.sum(1, keepdims=True)


class Decoder:
    def __init__(self, training, outcomes, params):
        side, self.alpha, self.beta = params
        bins = load.inputs(training, training, side)[0]
        idx = np.arange(256)
        expected = bins[:, idx//16].T
        self.error = (((expected//2 - (idx[:, None]%16)//2)**2) +
                      int(side)*(expected%2 != idx[:, None]%2)).astype(np.int16)
        self.out = outcomes.reshape(len(bins), -1).astype(float)
        self.calls = 0

    def values(self, errors, distances=0):
        self.calls += len(errors)
        w = posterior(self.alpha*errors + self.beta*distances)
        return (w @ self.out).reshape(len(w), 16, 15)

    def predict(self, tokens, distances=0):
        return self.values(self.error[tokens].sum(1), distances)


def project(model, x, early=False):
    count = 15 if early else 1
    streams = x.repeat(count, 0)
    mem = streams[:, :2]
    rows = np.arange(len(mem))
    for incoming in streams[:, 2:].T:
        pool = np.column_stack([mem, incoming])
        probabilities = model.predict(pool)
        options = pool[:, DROP]
        actions = model.predict(options.reshape(-1, 2)).argmax(1).reshape(len(rows), 3, 15)
        scores = np.take_along_axis(probabilities, actions, 1)
        utility = scores[rows, :, rows % 15] if early else scores.mean(2)
        mem = options[rows, utility.argmax(1)]
    return mem


class Belief:
    def __init__(self, model, train_x):
        self.model = model
        self.code = np.zeros((16384, len(model.out)), np.int16)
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

    def sqrt_density(self, errors):
        return np.sqrt(posterior(self.model.alpha*errors)).astype(np.float32)

    def retain(self, x):
        state = np.zeros(len(x), np.uint16)
        for token in x.T:
            address, back = np.unique(state.astype(int)*256+token, return_inverse=True)
            accumulated = self.code[address//256] + self.model.error[address%256]
            idx = (self.sqrt_density(accumulated) @ self.root.T).argmax(1)
            state = idx[back].astype(np.uint16)
        return state


def training():
    a = S.source('train')
    assert list(a['seed']) == list(range(23100, 23196))
    obs = S.records(X.TAP, range(23100, 23196))
    return a, obs


def subset(a, mask):
    return {k: v[mask] for k, v in a.items() if k in ('sequence', 'recent', 'dx', 'end', 'success')}


def calibrate():
    start = perf_counter()
    a, obs = training()
    validation = np.empty((6, len(PARAMS), 2))
    for j in range(6):
        test = a['seed'] % 6 == j
        train = ~test
        base = subset(a, train)
        tokens = writes(base, subset(a, test))
        d = fit.neighbor_distance(obs['recent'][train], obs['recent'][test], 'response_motion')
        for k, params in enumerate(PARAMS):
            model = Decoder(base, obs['y'][train], params)
            for col, n in enumerate((2, 8)):
                actions = model.predict(tokens[:, :n], d).argmax(1)
                validation[j, k, col] = fit.achieved(obs['y'][test], actions).mean()
    selected = validation.mean((0, 2)).argmax()
    report = dict(params=PARAMS, selected=PARAMS[selected], validation=validation.tolist(),
                  seconds=perf_counter()-start, inputs=hashes(), numpy=np.__version__)
    with (OUT / 'calibration.json').open('x') as f:
        json.dump(report, f, allow_nan=False)
    print(report['selected'], validation[:, selected].mean(0))


def hashes():
    files = [OUT / 'protocol.md', OUT / 'estimator.md', L.OUT / 'load_train.json',
             L.OUT / 'servo_rule.json', Path(__file__), Path(X.__file__), Path(fit.__file__),
             Path(C.__file__), Path(load.__file__)]
    return {str(p.relative_to(L.ROOT)): L.sha(p) for p in files}


def physical(raw, servo, matched):
    assert np.array_equal(raw['seed'], np.arange(23300, 23348))
    assert np.array_equal(raw['seed'], servo['seed'])
    assert np.all(servo['trace'][:, :, :, :X.TICKS] == servo['trace'][:, :, :1, :X.TICKS])
    if matched:
        for trace, recent in zip(servo['trace'], raw['recent']):
            X.verify_taps(trace, recent)
    trace = servo['trace']
    pos = trace[..., -1, 3:6]
    diff = pos - raw['recent'][:, :, None, 3:]
    dist = np.linalg.norm(diff[..., None, :]-S.GOALS, axis=-1)
    np.testing.assert_array_equal(servo['distance'], dist)
    y = (dist < .05) & ~servo['violation'][..., None]
    np.testing.assert_array_equal(y, servo['success'])
    for k in range(16):
        assert np.all(trace[:, :, k, :, -1] == S.motion(X.TAP, k))
    return trace[:, :, 0, X.TICKS-4:X.TICKS, :6], y


def rates(y, actions):
    return np.take_along_axis(y.reshape(-1, 16, 15), actions[:, None], 1)[:, 0]


def family(scores):
    return scores.reshape(48, -1).mean(1)


def measure(raw, servo, matched, a, obs, model, belief):
    recent, y = physical(raw, servo, matched)
    x = writes(a, raw)
    d = fit.neighbor_distance(obs['recent'], recent, 'response_motion')
    values, records, success = {}, {}, {}
    if matched:
        factors = load.factors(y)
        values.update({k: factors[k] for k in ['track_gain', 'track_no_common', 'ceiling']})
        values['best_per_load'] = factors['ceiling'] - factors['track_gain']
    else:
        values['ceiling'] = family(y.max(2))
    controls = []
    def evaluate(name, write, simple=False, tap=True, early=False, neighbor=False, stream=False):
        start, calls = perf_counter(), model.calls
        memory = write()
        distances = (d.repeat(15, 0) if early else d) if tap else 0
        if neighbor:
            actions = fit.choose(obs['y'], d, 31)
        elif stream:
            actions = model.values(belief.code[memory], distances).argmax(1)
        else:
            actions = model.predict(memory, distances).argmax(1)
        if early:
            actions = actions[np.arange(len(actions)), np.arange(len(actions))%15].reshape(-1, 15)
        elapsed = perf_counter() - start
        results = rates(y, actions)
        success[name] = results
        values[name] = family(results)
        if simple:
            controls.append(name)
        addresses = np.arange(48)[:, None, None], np.arange(9)[None, :, None], actions.reshape(48, 9, 15)
        records[name] = dict(seconds=elapsed, memory=memory.tolist(), actions=actions.tolist(),
                             persistent_bytes=memory.nbytes//len(memory),
                             forecasts=(model.calls-calls)/len(memory) if not neighbor else 1,
                             effort=float(servo['effort'][addresses].mean()),
                             violations=int(servo['violation'][addresses].sum()),
                             mean_distance_mm=float(1000*servo['distance'][(*addresses, np.arange(15))].mean()))
    evaluate('recent', lambda: x[:, :0], True)
    evaluate('reactive', lambda: x[:, :0], True, neighbor=True)
    evaluate('full', lambda: x, False)
    evaluate('causal', lambda: project(model, x))
    evaluate('goal_informed', lambda: project(model, x, True), early=True)
    evaluate('no_feedback', lambda: x[:, :0], tap=False)
    evaluate('full_no_feedback', lambda: x, tap=False)
    evaluate('causal_no_feedback', lambda: np.array(records['causal']['memory'], dtype=np.uint8), tap=False)
    idx = C.simple(x)
    del idx['motion'], idx['medium_fast']
    idx.update(middle=C.select_by(-np.abs(x.astype(int)//16-8)),
               contact=idx['first'], high=C.select_by((x.astype(int)%16)//2))
    for key, indices in idx.items():
        evaluate(key, lambda: np.take_along_axis(x, indices, 1), True)
    evaluate('belief', lambda: belief.retain(x), True, stream=True)
    assert records['belief']['persistent_bytes'] == 2
    if matched:
        for name in ('recent', 'reactive'):
            actions = np.asarray(records[name]['actions']).reshape(48, 3, 3, 15)
            assert np.all(actions == actions[:, :1])
    else:
        np.testing.assert_array_equal(servo['feedback'].reshape(-1, 15), records['reactive']['actions'])
    pair_out = []
    for pair in PAIRS:
        actions = model.predict(x[:, pair], d).argmax(1)
        pair_out.append(rates(y, actions))
    outcomes = np.stack(pair_out, 1)
    values['privileged_pair'] = family(outcomes.mean(2).max(1))
    values['privileged_per_goal'] = family(outcomes.max(1))
    assert np.all(success['causal'].mean(1) <= outcomes.mean(2).max(1)+1e-10)
    assert np.all(success['goal_informed'] <= outcomes.max(1))
    baseline = max(['recent', 'reactive'], key=lambda name: values[name].mean())
    best = max(controls, key=lambda name: values[name].mean())
    for key, left, right in [('history_gain','full',baseline), ('causal_gain','causal',baseline),
                             ('lead','causal',best), ('pair_headroom','privileged_pair',best),
                             ('max_headroom','ceiling',best), ('switch','goal_informed','causal'),
                             ('memory_over_reactive','causal','reactive'),
                             ('belief_over_reactive','belief','reactive'),
                             ('belief_over_causal','belief','causal'),
                             ('strongest_over_full',best,'full'),
                             ('feedback_on_causal','causal','causal_no_feedback'),
                             ('feedback_on_full','full','full_no_feedback'),
                             ('feedback_alone','reactive','no_feedback')]:
        values[key] = values[left] - values[right]
    values['recovery_excess'] = values['causal_gain'] - .70*values['history_gain']
    estimates = C.summarize(values)
    by_goals = {k: v.reshape(48, 9, 5, 3).mean((0, 1, 3)).tolist() for k, v in success.items()}
    paired = {}
    for name in ('causal', 'belief', 'full'):
        paired[name] = dict(gained=int((success[name] & ~success['reactive']).sum()),
                            lost=int((~success[name] & success['reactive']).sum()))
    print('matched', matched, best, baseline, flush=True)
    for k, est in estimates.items():
        print(k, round(est['mean']*100, 2), np.round(np.array(est['ci'])*100, 2))
    return dict(best=best, baseline=baseline, records=records, scores=estimates, paired=paired, by_goals=by_goals)


def experiments():
    start = perf_counter()
    freeze = json.loads((OUT / 'calibration.json').read_text())
    assert freeze['inputs'] == hashes()
    a, obs = training()
    model = Decoder(a, obs['y'], freeze['selected'])
    belief = Belief(model, writes(a, a))
    elapsed = perf_counter() - start
    bank = json.loads((OUT/'bank.json').read_text())
    assert bank['data'] == L.sha(BUILD/'matched.npz')
    assert all(L.sha(L.ROOT/k) == v for k, v in bank['sources'].items())
    matched = dict(np.load(BUILD/'matched.npz'))
    dev = S.source('dev')
    np.testing.assert_array_equal(dev['seed'], matched['seed'])
    matched['sequence'] = dev['sequence']
    primary = measure(matched, matched, True, a, obs, model, belief)
    comparison = measure(S.source('dev'), X.original(), False, a, obs, model, belief)
    contrast = {k:np.subtract(v['families'], comparison['scores'][k]['families'])
                for k, v in primary['scores'].items() if k in comparison['scores']}
    report = dict(matched=primary, original=comparison, intervention=C.summarize(contrast),
                  calibration=L.sha(OUT/'calibration.json'), input=L.sha(OUT/'bank.json'),
                  bootstrap=dict(seed=191223, draws=20000), total_seconds=perf_counter()-start,
                  setup_seconds=elapsed, shared_codebook=belief.code.nbytes+belief.root.nbytes)
    with (OUT / 'scores.json').open('x') as f:
        json.dump(report, f, allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('calibrate', 'evaluate'))
    args = p.parse_args()
    calibrate() if args.stage == 'calibrate' else experiments()
