"""Decision value, observability and matched streaming controls for loaded Panda transport."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from scripts.evaluate import libero_extension_score as old
from scripts.evaluate import libero_next_collect as src
from scripts.evaluate import libero_next_slide as slide

OUT, sha = src.OUT, src.f.sha
N = 4 * len(src.FIT)
M = 4 * len(src.VAL)
SCHEDULE = dict(fifo=(58, 59), coverage=(0, 59), fixed=(19, 39), press=(6, 46))
DRAWS = np.random.default_rng(65433).integers(0, M // 4, (20000, M // 4))


def load(seed, slippery):
    path = OUT / 'families' / f'seed_{seed}.json'
    p = json.loads(path.read_text())
    assert p['seed'] == seed and p['source'] == sha(Path(src.__file__))
    assert p['protocol'] == sha(OUT / 'protocol.md')
    assert p['hash'] == sha(src.WORK / f'state_{seed}.npz')
    assert p['meta']['source'] == sha(Path(src.f.__file__))
    assert [tuple(x['pair']) for x in p['episodes']] == src.MATERIALS
    assert p['steps'] == 44 + 4 * (3 * 20 + sum(row[2] + 9 for row in src.ACTIONS) + 24)
    rows, elapsed, steps = p['episodes'], p['seconds'], p['steps']
    if slippery:
        addition = OUT / 'slide' / path.name
        q = json.loads(addition.read_text())
        assert q['seed'] == seed and q['source'] == sha(Path(slide.__file__))
        assert q['protocol'] == sha(OUT / 'slide_protocol.md')
        assert q['parent'] == sha(path) and q['steps'] == (p['steps'] - 44)//2
        assert [tuple(x['pair']) for x in q['episodes']] == list(slide.SLIDE)
        rows, elapsed, steps, path = q['episodes'] + rows[:2], q['seconds'], q['steps'], addition
    for row in rows:
        assert row['recent'] == rows[0]['recent'] and row['repeated_id'] == 0
        assert len(row['probes']) == 3 and len(row['trials']) == 16
        for test, command in zip(row['probes'] + row['trials'], src.PROBES + src.ACTIONS):
            assert len(test['drive']) == len(test['trace']) == command[2] + 9
            np.testing.assert_allclose(np.linalg.norm(test['quat'],axis=-1), 1., atol=1e-7)
            assert test['effort'] == np.square(test['drive']).sum()
            expected = src.criteria(test['position'], test['seated'], test['loss'], test['unsafe'], test['outside'])
            assert all(test[k] == v for k, v in expected.items())
        for j in range(0,16,4):
            chunk = row['trials'][j:j + 4]
            assert all(a['trace'][:9] == chunk[0]['trace'][:9] for a in chunk)
    return rows, elapsed, steps, sha(path)


def inputs(rows):
    recent = np.array([[r[0] for r in obj['recent']] for obj in rows], dtype=np.int16)
    history = np.array([[x['trace'] for x in obj['probes']] for obj in rows], dtype=np.int16)
    assert recent.shape == (N+M, 4, 4) and history.shape == (N+M, 3, 20, 4)
    assert np.array_equal(recent, recent[::4].repeat(4,axis=0))
    prefix = np.array([[obj['trials'][j]['trace'][5:9] for j in range(0, 16, 4)] for obj in rows], dtype=np.int16)
    assert prefix.shape == (N+M, 4, 4, 4)
    return recent, history.reshape(N+M, 60, 4), prefix


def summarize(trace):
    state = np.zeros((len(trace), 3, 2), dtype=np.int16)
    for t, frame in enumerate(trace.transpose(1, 0, 2)):
        slot, time_in_stroke = divmod(t, 20)
        if time_in_stroke == 0:
            state[:, slot] = frame[:, 1::2]
        if time_in_stroke == 19:
            change = frame[:, 1::2].astype(np.int32) - state[:, slot]
            assert abs(change).max() < 32768
            state[:, slot] = change
    assert state.nbytes == len(trace)*12
    return state


def adaptive_duration(prefix, first, labels, test):
    profiles = first // 4
    candidate = []
    for j in range(4):
        d = old.distances(prefix[:, j], N).sum(1)
        candidate.append(old.commands(d, labels[:, :, 4*j:4*j + 4]) + 4*j)
    cand = np.stack(candidate, axis=-1)
    action = np.take_along_axis(cand, profiles[..., None], axis=-1)[..., 0]
    assert np.array_equal(action//4, profiles)
    optimal = test.reshape(len(test), 3, 4, 4).max(-1)
    ceiling = np.take_along_axis(optimal, profiles[..., None], axis=-1)[..., 0]
    return action, ceiling


def values(x):
    return old.base.stats(x, DRAWS)


def scalar(x):
    return x.reshape(M//4, -1).mean(1)


def oracle(y):
    result = old.physical_bounds(y)
    result['by_plate'] = result.pop('by_mass')
    result['by_package'] = result.pop('by_friction')
    return result


def diagnostic(d):
    classes = np.eye(4, dtype=int)[np.arange(N) % 4]
    result = {}
    for k, x in d.items():
        pred = old.commands(x, classes)
        true = np.arange(M) % 4
        result[k] = {name:values(scalar(v)) for name, v in dict(pair=pred == true,
                     plate=pred//2 == true//2, package=pred%2 == true%2).items()}
    return result


def analyze(outcomes, recent, hist, prefix, pca, trend):
    y, test = outcomes[:N], outcomes[N:]
    metrics = oracle(test)
    actions = dict(recent=old.commands(recent,y), history=old.commands(recent+hist.sum(1),y))
    assert np.array_equal(actions['recent'], actions['recent'][::4].repeat(4, 0))
    hv = scalar(old.response(test,actions['history']))
    rv = scalar(old.response(test,actions['recent']))
    assert (rv <= metrics['common']).all()
    gain = (hv - rv).mean()
    state_gain = (metrics['physical'] - metrics['common']).mean()
    proceed = gain >= .15 and state_gain > 0
    actions.update(projection=old.commands(recent+pca,y),displacement=old.commands(recent+trend,y))
    actions['reactive'], opt_duration = adaptive_duration(prefix,actions['recent'],y,test)
    metrics['privileged_duration'] = scalar(opt_duration)
    physical = y.reshape(-1,4,3,16).mean(0)
    actions['known_materials'] = np.tile(physical.argmax(-1),(M//4,1))
    paths = {}
    if proceed:
        for rule, (a,b) in SCHEDULE.items():
            actions[rule] = old.commands(recent + hist[:, a] + hist[:, b], y)
        ahead = []
        for goal in (None, 0, 1, 2):
            path = old.retention(hist, y, goal)
            paths[str(goal)] = path.tolist()
            evidence = hist[np.arange(M)[:,None],path[:,-1]].sum(1)
            chosen = old.commands(recent + evidence, y)
            if goal is None:
                actions['causal'] = chosen
            else:
                ahead.append(chosen[:,goal])
        actions['advance'] = np.stack(ahead,1)
        extra = old.pair_ceiling(hist, recent, y, test)
        metrics.update({k:scalar(v) for k,v in extra.items()})
    rewards = {k:old.response(test,a) for k,a in actions.items()}
    metrics.update({k:scalar(v) for k,v in rewards.items()})
    simple = ['recent','projection','displacement','reactive']
    if proceed:
        simple += [*SCHEDULE, 'reservoir']
        assert np.all(metrics['causal'] <= metrics['any_shared'])
    best = max(simple,key=lambda k:metrics[k].mean())
    deltas = {}
    for a, b in [('physical','common'),('by_plate','common'),('by_package','common'),
                 ('physical','by_plate'),('physical','by_package'),('history','recent'),
                 ('any_goal','singleton_goal'),('any_shared','singleton_goal'),
                 ('causal','history'),('advance','causal'),('causal','recent'),
                 *((k,'history') for k in simple),*((x,k) for k in simple for x in
                  ('physical','history','causal','any_shared','any_goal'))]:
        if a in metrics and b in metrics:
            deltas[a+'_minus_'+b] = values(metrics[a]-metrics[b])
    scores = {k:values(v) for k,v in metrics.items()}
    by_material = {k:v.reshape(-1,4,3).mean((0,2)).tolist() for k,v in rewards.items()}
    by_material['physical'] = test.max(-1).reshape(-1,4,3).mean((0,2)).tolist()
    return dict(metrics=scores, effects=deltas, by_material=by_material, act={k:v.tolist() for k,v in actions.items()},
                paths=paths, strongest=best, eligible=bool(proceed),
                recovered=float((metrics['causal']-rv).mean()/gain) if proceed else None,
                forecast_agreement=float((actions['projection']==actions['history']).mean()))


def score(slippery):
    start = time.monotonic()
    seeds = (*src.FIT,*src.VAL)
    data = [load(seed, slippery) for seed in seeds]
    rows = [r for packet, *_ in data for r in packet]
    recent, trace, prefix = inputs(rows)
    now = old.distances(recent,N).sum(1)
    d = old.distances(trace,N)
    projection, params = old.stream_pca(trace, N, 4)
    trend = old.distances(summarize(trace), N).sum(1)
    classifiers = diagnostic(dict(recent=now,history=now+d.sum(1),displacement=now+trend,projection=now+projection))
    results = {}
    for name in ('success','plate_only'):
        table = np.array([[x[name] for x in r['trials']] for r in rows],dtype=bool).transpose(0,2,1)
        assert table.shape == (N+M,3,16)
        results[name] = analyze(table,now,d,prefix,projection,trend)
    records = [x for r in rows[N:] for x in r['trials']]
    tips = np.array([x['trace'][-2:] for x in records])
    drift = np.linalg.norm(tips[:,1,2:]-tips[:,0,2:],axis=1)
    outcome = np.array([any(x['success']) for x in records])
    return dict(source=sha(Path(__file__)), helper=sha(Path(old.__file__)), protocol=sha(OUT/'protocol.md'),
                slide_plan=sha(OUT/'slide_protocol.md'), low_traction=slippery,
                hashes={seed:rec[-1] for seed, rec in zip(seeds, data)},
                fit=list(src.FIT), evaluation=list(src.VAL), material_order=[x['pair'] for x in rows[:4]],
                worker_s=sum(x[1] for x in data), steps=sum(x[2] for x in data),
                probe_contacts=sum(t['contacts'] > 0 for r in rows for t in r['probes']),
                on_table=sum(not t['unsafe'] for t in records),
                lost=sum(t['loss'] for t in records), unsupported=sum(not t['seated'] for t in records),
                final_over_two_mm=int((drift>2).sum()), successful_drift=int((outcome & (drift>2)).sum()),
                any_goal_reached=int(outcome.sum()), n_commands=len(records),
                projection=params, identification=classifiers, results=results, score_s=time.monotonic()-start)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slide', action='store_true')
    args = parser.parse_args()
    result = score(args.slide)
    dest = OUT / ('slide_results.json' if args.slide else 'results.json')
    with dest.open('x') as file:
        file.write(json.dumps(result, allow_nan=False, separators=(',',':'))+'\n')
    for name, run in result['results'].items():
        print(name, run['strongest'], run['recovered'])
        for key, row in run['metrics'].items():
            print(key, *(round(row[x],2) for x in ('points','lo','hi')))


if __name__ == '__main__':
    main()
