"""Reconstruct action values and audit both same-setup studies from raw coordinates."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np

from scripts.evaluate import libero_next_collect as source
from scripts.evaluate import libero_next_score as screen

OUT, sha = source.OUT, source.f.sha
N, M = 48, 64
DRAWS = np.random.default_rng(65433).integers(16, size=(20000, 16))


def report(x):
    vals = np.asarray(x).reshape(16, -1).mean(1) * 100.
    low, high = np.quantile(vals[DRAWS].mean(1), [.025, .975])
    return dict(points=float(vals.mean()), lo=float(low), hi=float(high))


def all_data(low, rec):
    data = []
    for seed in range(15101,15129):
        path = OUT / 'families' / f'seed_{seed}.json'
        rows = json.loads(path.read_text())['episodes']
        if low:
            path = OUT / 'slide' / f'seed_{seed}.json'
            rows = json.loads(path.read_text())['episodes'] + rows[:2]
        assert sha(path) == rec['hashes'][str(seed)]
        assert all(r['recent'] == rows[0]['recent'] for r in rows)
        for ix,r in enumerate(rows):
            for j, tr in enumerate(r['trials'] + r['probes']):
                if tr['unsafe']:
                    assert not low and (seed, ix, j) == (15111, 2, 3)
                if any(tr['success']):
                    assert tr['position'][1][2] > tr['position'][0][2]
                if j < 16:
                    assert tr['drive'][:9] == r['trials'][j//4*4]['drive'][:9]
                    assert tr['trace'][:9] == r['trials'][j//4*4]['trace'][:9]
        data.extend(rows)
    return data


def distances(all_rows):
    x = np.asarray(all_rows).reshape(N+M,-1)
    return ((x[N:,None].astype(np.int64)-x[None,:N])**2).sum(-1)


def neighbors(d,y):
    rank = np.sort(d,axis=-1)[...,4:5]
    yes = (d <= rank).astype(float)
    cnt = yes @ y.reshape(N,-1).astype(float)
    return cnt.reshape(*yes.shape[:-1], *y.shape[1:]).argmax(-1)


def realized(y,act):
    return y[np.arange(M)[:,None],np.arange(3),act].astype(float)


def reconstruct(rows, name):
    responses = []
    for row in rows:
        table = []
        for trial in row['trials']:
            p,b = np.array(trial['position'])
            ok = not trial['outside']
            dest = p
            if name == 'success':
                dest = b
                ok = (not trial['unsafe'] and not trial['loss'] and trial['seated']
                      and np.linalg.norm(p[:2]-b[:2]) <= .018)
            table.append([ok and abs(dest[0] - .075) <= .030 and abs(dest[1]-g) <= .008
                          for g in (.18,.21,.24)])
        responses.append(np.array(table).T)
    return np.array(responses,dtype=int)


def stronger(y, actual, now, trace):
    profile = neighbors(now, y.reshape(N,3,4,4).max(-1))
    decisions = []
    for i in range(4):
        scores = distances(trace[:,i])
        decisions.append(4*i + neighbors(scores,y[:,:,4*i:4*i+4]))
    action = np.take_along_axis(np.stack(decisions,-1),profile[:,:,None],axis=-1).squeeze(-1)
    adaptive = realized(actual,action)
    best_duration = actual.reshape(M,3,4,4).max(-1)
    ideal = realized(best_duration,profile)
    bound = best_duration.reshape(16,4,3,4).mean(1).max(-1)
    assert np.all(adaptive <= ideal)
    assert np.all(ideal.reshape(16,4,3).mean(1) <= bound)
    return action, adaptive, ideal, bound


def evaluate(rows, results, name, low):
    full = reconstruct(rows, name)
    train, test = full[:N], full[N:]
    now = distances([[s[0] for s in r['recent']] for r in rows])
    h = np.asarray([[q['trace'] for q in r['probes']] for r in rows],dtype=np.int64)
    tr = np.asarray([[r['trials'][j]['trace'][5:9] for j in range(0,16,4)] for r in rows])
    delta = distances(h[:,:,-1,1::2]-h[:,:,0,1::2])
    obs = h.reshape(len(h),60,4)
    scores = {k:np.array(v) for k,v in results['act'].items()}
    for k,d in [('recent',now),('history',now+distances(h)),('displacement',now+delta)]:
        np.testing.assert_array_equal(scores[k],neighbors(d,train))
    checked = 0
    for k,v in scores.items():
        ev = report(realized(test,v))
        for key in ev:
            np.testing.assert_allclose(ev[key], results['metrics'][k][key], atol=1e-9, rtol=0)
        checked += v.size
    state = test.reshape(16,4,3,16)
    maxval = state.max(-1)
    common = state.sum(1).max(-1) / 4.
    exact = np.all(state == maxval[...,None],axis=1).any(-1)
    for k,x in [('common',common), ('physical',maxval), ('no_shared',~exact)]:
        np.testing.assert_allclose(results['metrics'][k]['by_family'], x.reshape(16,-1).mean(-1)*100.)
    writes = 0
    if results['eligible']:
        each = np.stack([distances(obs[:,i]) for i in range(60)],axis=1)
        pairs = np.array(list(combinations(range(60),2)))
        all_scores = []
        for part in np.array_split(pairs,20):
            costs = now[:,None] + each[:,part[:,0]] + each[:,part[:,1]]
            ids = neighbors(costs,train)
            all_scores.append(test[np.arange(M)[:,None,None],np.arange(3),ids])
        pair = np.concatenate(all_scores,axis=1)
        singles = neighbors(now[:,None] + each,train)
        single = test[np.arange(M)[:,None,None],np.arange(3),singles]
        empty = realized(test,scores['recent'])[:,None]
        choices = np.concatenate((empty,single,pair),axis=1)
        check = dict(any_goal=choices.max(1), singleton_goal=single.max(1),
                     any_shared=choices.sum(-1).max(-1) / 3., reservoir=pair.mean(1))
        for k,x in check.items():
            np.testing.assert_allclose(results['metrics'][k]['by_family'], x.reshape(16,-1).mean(-1)*100.)
        for goal, path in results['paths'].items():
            z = np.array(path)
            assert z.shape == (M,59,2) and (z[:,0] == [0,1]).all()
            for t in range(1,59):
                a,b = z[:,t-1],z[:,t]
                assert (b[:,0]<b[:,1]).all()
                assert ((b==t+1)|(b[:,:,None]==a[:,None]).any(-1)).all()
                writes += M
            evidence = each[np.arange(M)[:,None],z[:,-1]].sum(1)
            picked = neighbors(now+evidence,train)
            if goal == 'None':
                np.testing.assert_array_equal(picked, scores['causal'])
            else:
                np.testing.assert_array_equal(picked[:,int(goal)],scores['advance'][:,int(goal)])
    act, adaptive, ideal, bound = stronger(train,test,now,tr)
    recent = realized(test,scores['recent'])
    first = realized(test,scores['reactive'])
    sensitivity = {}
    if not low and name == 'plate_only':
        altered = train.copy()
        altered[42,:,3] = 1
        for key,d in [('recent',now),('history',now+distances(h)),('displacement',now+delta)]:
            baseline = realized(test,scores[key])
            high = realized(test,neighbors(d,altered))
            alternatives = [baseline.mean()]
            for g in range(3):
                copy = baseline.copy()
                copy[:,g] = high[:,g]
                alternatives.append(copy.mean())
            sensitivity[key] = np.multiply(alternatives,100.).tolist()
    return dict(actions_checked=checked, writes_checked=writes, stronger_actions=act.tolist(),
                adaptive=report(adaptive), optimal_after_choice=report(ideal), common_profile_bound=report(bound),
                adaptive_minus_recent=report(adaptive-recent), adaptive_minus_first=report(adaptive-first),
                sensitive_plate_only=sensitivity)


def main():
    obj = dict(source=sha(Path(__file__)), plan=sha(OUT/'feedback.md'), replay=sha(OUT/'replay.json'))
    for name, low in [('results',False), ('slide_results',True)]:
        path = OUT / (name + '.json')
        rec = json.loads(path.read_text())
        assert rec['source'] == sha(Path(screen.__file__))
        rows = all_data(low, rec)
        data = {target:evaluate(rows,rec['results'][target],target,low) for target in rec['results']}
        obj[name] = dict(source=sha(path), **data)
        for task,d in data.items():
            print(name,task,{k:v for k,v in d.items() if k!='stronger_actions'})
    with (OUT/'verification.json').open('x') as dst:
        dst.write(json.dumps(obj, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
