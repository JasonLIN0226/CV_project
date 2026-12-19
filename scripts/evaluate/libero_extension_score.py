"""Paired F1 and E3 controls for the visually identical LIBERO plate load."""
from itertools import combinations
from pathlib import Path
import json
import time

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as base
from scripts.evaluate import libero_extension_collect as src


def read(seed):
    path = src.OUT / f'families/seed_{seed}.json'
    packet = json.loads(path.read_text())
    old = base.load(seed, src.WORK / 'f1')
    assert packet['source'] == f.sha(Path(src.__file__))
    assert packet['seed'] == seed and packet['protocol'] == f.sha(src.OUT/'protocol.md')
    assert packet['original'] == f.sha(f.OUT / f'families/seed_{seed}.json')
    assert packet['transforms'] == f.sha(src.WORK / f'rgb_saved/seed_{seed}.npz')
    assert packet['scale'] == src.SCALE and old['metadata']['versions'] == packet['versions']
    assert [r['mu'] for r in packet['siblings']] == [f.MU[j] for j in src.IDX]
    count = 0
    for r in packet['siblings']:
        assert r['recent'] == old['siblings'][0]['recent']
        assert len(r['probes']) == 3 and len(r['choices']) == 16 and r['repeated_id'] == 0
        for z in r['probes'] + r['choices']:
            assert z['success'] == bool(z['reward']) and z['reward'] in (0., 1.)
            assert np.isfinite(z['effort']) and z['effort'] >= 0
            np.testing.assert_allclose(np.linalg.norm(z['quat']), 1., rtol=0, atol=1e-8)
            np.testing.assert_allclose(np.linalg.norm(np.array(z['position'][:2])-[-.05,.21]),
                                       z['distance'], rtol=0, atol=1e-7)
            count += z['steps']
        count += r['choices'][0]['steps']
    assert count == packet['steps']
    with np.load(src.WORK / f'f1/seed_{seed}.npz', allow_pickle=False) as z:
        delta = float(np.max(np.abs(z['state_0']-z['state_1'])))
        np.testing.assert_array_equal(z['drive_0'], z['drive_1'])
    return [old['siblings'][i] for i in src.IDX] + packet['siblings'], packet, delta


def signals(rows):
    hist = np.asarray([[r['signals'] for r in s['probes']] for s in rows], dtype=np.int32)
    now = np.asarray([s['recent'] for s in rows], dtype=np.int32)
    assert hist.shape == (len(rows),3,40,10) and now.shape == (len(rows),4,10)
    if max(abs(hist).max(), abs(now).max()) >= 32768:
        raise ValueError('Reading outside signed 16 bit bound')
    return hist.reshape(len(rows),120,10).astype(np.int16), now.astype(np.int16)


def distances(x, n):
    delta = x[n:, :, None, :].astype(np.int64)-x[:n].transpose(1,0,2)[None]
    return (delta*delta).sum(-1)


def endpoints(history):
    state = np.zeros((len(history),3,3), dtype=np.int16)
    for t, x in enumerate(history.transpose(1,0,2)):
        i, j = divmod(t,40)
        if j == 0:
            state[:, i] = x[:, :3]
        if j == 39:
            gap = x[:, :3].astype(np.int32) - state[:, i]
            assert np.abs(gap).max() < 32768
            state[:, i] = gap
    assert state.nbytes == len(state)*18
    return state


def stream_pca(hist, n, rank=10):
    train = hist[:n].reshape(n,-1).astype(np.float64)
    mean = train.mean(0)
    _, sv, basis = np.linalg.svd(train-mean,full_matrices=False)
    w = basis[:rank].reshape(rank,hist.shape[1],hist.shape[2]).astype(np.float32)
    center = mean.reshape(hist.shape[1:]).astype(np.float32)
    state = np.zeros((len(hist),rank),dtype=np.float32)
    for t, observed in enumerate(hist.transpose(1,0,2)):
        state += (observed-center[t]) @ w[:,t].T
    assert state.nbytes == len(hist)*rank*4
    exact = (hist.reshape(len(hist),-1)-mean) @ basis[:rank].T
    np.testing.assert_allclose(state,exact,rtol=1e-4,atol=2e-4)
    diff = state[n:,None].astype(np.float64)-state[None,:n]
    return (diff**2).sum(-1), dict(rank=int(np.linalg.matrix_rank(train-mean)),
                                  retained=float((sv[:rank]**2).sum()/(sv**2).sum()),
                                  max_difference=float(np.max(abs(state-exact))))


def votes(d, labels):
    if d.shape[-1] != len(labels) or len(labels) < 5:
        raise ValueError('Training templates mismatch')
    which = d <= np.partition(d,4,axis=-1)[...,4,None]
    counts = which.astype(np.int16) @ labels.reshape(len(labels),-1).astype(np.int16)
    return counts.reshape(*d.shape[:-1], *labels.shape[1:])


def commands(d, labels):
    return votes(d, labels).argmax(-1)


def response(labels, actions):
    if len(actions) != len(labels):
        raise ValueError('Test index mismatch')
    i = np.arange(len(labels)).reshape(len(labels), *((1,)*(actions.ndim-1)))
    return labels[i, np.arange(labels.shape[1]), actions]


def retention(d, labels, goal=None):
    n, clocks, _ = d.shape
    idx = np.arange(n)[:,None]
    keep = np.tile([0,1],(n,1))
    trail = [keep]
    for t in range(2,clocks):
        slots = np.column_stack((keep,np.full(n,t)))
        vis = d[idx,slots]
        total = vis.sum(1,keepdims=True)
        chosen = commands(total-vis,labels)
        full = votes(total,labels)
        values = np.take_along_axis(full,chosen[...,None],axis=-1)[...,0]
        scores = values.sum(-1) if goal is None else values[:,:,goal]
        drop = scores.argmax(1)
        keep = slots[np.arange(3) != drop[:,None]].reshape(n,2)
        trail.append(keep)
    return np.stack(trail,axis=1).astype(np.uint8)


def physical_bounds(test):
    x = test.reshape(-1,2,2,*test.shape[1:]).astype(float)
    optimum = x.max(-1)
    common = x.mean(axis=(1,2)).max(-1)
    by_mass = x.mean(2).max(-1).mean(1)
    by_friction = x.mean(1).max(-1).mean(1)
    best = optimum.mean(axis=(1,2))
    never_shared = ~(x == optimum[...,None]).all(axis=(1,2)).any(-1)
    for v in (by_mass,by_friction):
        assert np.all(v>=common) and np.all(best>=v)
    assert np.array_equal(never_shared,best>common)
    return {k:v.mean(-1) for k,v in dict(physical=best,common=common,
            by_mass=by_mass,by_friction=by_friction,no_shared=never_shared,all_fail=1-best).items()}


def pair_ceiling(d, now, y, test, block=128):
    clocks = d.shape[1]
    pairs = np.array(list(combinations(range(clocks),2)))
    current = response(test,commands(now,y))[:,None]
    one = response(test,commands(now[:,None]+d,y))
    pair_res = []
    for i in range(0,len(pairs),block):
        a,b = pairs[i:i+block].T
        ids = commands(now[:,None]+d[:,a]+d[:,b],y)
        pair_res.append(response(test,ids))
    two = np.concatenate(pair_res,axis=1)
    all_sizes = np.concatenate([current,one,two],axis=1)
    return dict(reservoir=two.mean(1),pair_goal=two.max(1),singleton_goal=one.max(1),
                any_goal=all_sizes.max(1),
                any_shared=all_sizes[np.arange(len(test)),all_sizes.sum(-1).argmax(1)])


def score(table, d, now, other, draws):
    n, m = len(now), now.shape[-1]
    y, test = table[:m], table[m:]
    act = {'recent':commands(now,y),'history':commands(now+d.sum(1),y)}
    for name, val in other.items():
        act[name] = commands(now+val,y)
    prior = y.reshape(-1,4,*y.shape[1:]).mean(0).argmax(-1)
    act['known_parameters'] = np.tile(prior,(n//4,1))
    assert np.array_equal(act['recent'],act['recent'][::4].repeat(4,0))
    for name,(j,k) in {'fifo':(118,119),'fixed':(39,79),'coverage':(0,119),'press':(15,95)}.items():
        act[name] = commands(now+d[:,j]+d[:,k],y)
    paths = {}
    advice = []
    for g in (None,*range(test.shape[1])):
        path = retention(d,y,g)
        paths[str(g)] = path.tolist()
        chosen = commands(now+d[np.arange(n)[:,None],path[:,-1]].sum(1),y)
        if g is None:
            act['causal'] = chosen
        else:
            advice.append(chosen[:,g])
    act['advance'] = np.stack(advice,axis=1)
    raw = {k:response(test,v) for k,v in act.items()}
    raw.update(pair_ceiling(d,now,y,test))
    assert np.all(raw['causal'].sum(-1) <= raw['any_shared'].sum(-1))
    assert np.all(raw['advance'] <= raw['any_goal'])
    assert np.all(raw['any_goal'] <= test.max(-1))
    avg = {k:v.reshape(n//4,-1).mean(1) for k,v in raw.items()}
    avg.update(physical_bounds(test))
    assert np.all(avg['recent']<=avg['common'])
    strong = max(('recent','endpoints','pca','fifo','fixed','coverage','press','reservoir'),
                 key=lambda k:avg[k].mean())
    effects = {}
    for a, b in [('physical','common'),('physical','by_mass'),('physical','by_friction'),
                 ('by_mass','common'),('by_friction','common'),('history','recent'),
                 ('pca','history'),('endpoints','history'),('causal','recent'),
                 ('causal','history'),('any_goal','singleton_goal'),
                 *((a,b) for a in ('causal','any_goal','any_shared','physical') for b in
                   ('pca','endpoints','fixed','fifo','coverage','press','reservoir','recent'))]:
        effects[a+'_minus_'+b] = base.stats(avg[a]-avg[b],draws)
    per_setting = {k:v.reshape(n//4,2,2,-1).mean(axis=(0,3)).tolist() for k,v in raw.items()}
    gain = np.mean(avg['history']-avg['recent'])
    recovery = np.mean(avg['causal']-avg['recent'])
    return dict(metrics={k:base.stats(v,draws) for k,v in avg.items()},effects=effects,
                act={k:v.tolist() for k,v in act.items()},path=paths,
                by_parameter=per_setting, pca_agreement=float(np.mean(act['pca']==act['history'])),
                strongest=strong, recovery=float(recovery/gain) if gain>0 else None)


def main():
    start = time.monotonic()
    ids = (*f.FIT,*f.VAL)
    packets = [read(seed) for seed in ids]
    rows = [r for p,_,_ in packets for r in p]
    n = 4*len(f.FIT)
    hist, recent = signals(rows)
    now = distances(recent,n).sum(1)
    assert np.array_equal(now,now[::4].repeat(4,axis=0))
    d = distances(hist,n)
    exact = np.zeros_like(now)
    for t in range(hist.shape[1]):
        exact += d[:,t]
    np.testing.assert_array_equal(exact, d.sum(1))
    pca, meta = stream_pca(hist,n)
    other = dict(pca=pca,endpoints=distances(endpoints(hist),n).sum(1))
    draws = np.random.default_rng(65433).integers(0,len(f.VAL),(20000,len(f.VAL)))
    result = {k:score(table,d,now,other,draws) for k,table in base.outcomes(rows).items()}
    data = dict(source=f.sha(Path(__file__)), protocol=f.sha(src.OUT/'protocol.md'),
                analysis=f.sha(src.OUT/'analysis.md'),rng=65433,draws=len(draws),fit=f.FIT,dev=f.VAL,
                receipts={i:f.sha(src.OUT / f'families/seed_{i}.json') for i in ids},
                pca=meta, contact=sum(z['contact_count']>0 for a in rows for z in a['probes']),
                off_table=sum(z['outside'] for a in rows[n:] for z in a['choices']),
                steps=sum(p['steps'] for _,p,_ in packets),
                worker_s=sum(p['elapsed'] for _,p,_ in packets),
                state_difference=max(v for _,_,v in packets),
                scoring_s=time.monotonic()-start,results=result)
    with (src.OUT/'summary.json').open('x') as dst:
        dst.write(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    for key, val in result.items():
        print(key, val['strongest'], val['recovery'])
        for name, row in val['metrics'].items():
            print(name,*(round(row[k],2) for k in ('points','lo','hi')))


if __name__ == '__main__':
    main()
