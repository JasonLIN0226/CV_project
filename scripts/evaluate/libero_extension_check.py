"""Independent endpoint, path, observability and paired-result checks."""
import json
from pathlib import Path

import numpy as np

from scripts.evaluate import physical_libero as f

ROOT = f.ROOT/'runs/libero_extension_20261214'


def selections(d,y):
    ranks = np.argsort(d,axis=-1,kind='stable')
    threshold = np.take_along_axis(d,ranks[...,4:5],axis=-1)
    keep = (d<=threshold).astype(np.float64)
    votes = keep @ y.reshape(len(y),-1).astype(np.float64)
    return votes.reshape(*d.shape[:-1],y.shape[1],16).argmax(-1)


def check_paths(obs, y, recent, path, actions, goal):
    idx = np.arange(len(obs))
    assert path.shape == (len(obs),119,2) and (path[:,0]==[0,1]).all()
    for t in range(1,path.shape[1]):
        new = path[:,t]
        assert (new[:,0]<new[:,1]).all()
        assert np.all((new==t+1)|(path[:,t-1,None,:]==new[:,:,None]).any(-1))
    dist = recent + obs[idx,path[:,-1,0]] + obs[idx,path[:,-1,1]]
    out = selections(dist,y)
    if goal is None:
        np.testing.assert_array_equal(out,actions)
    else:
        np.testing.assert_array_equal(out[:,goal],actions[:,goal])


def test_input():
    s = json.loads((ROOT/'summary.json').read_text())
    data = []
    for seed in (*s['fit'],*s['dev']):
        raw = ROOT/f'families/seed_{seed}.json'
        assert f.sha(raw)==s['receipts'][str(seed)]
        old = json.loads((f.OUT/f'families/seed_{seed}.json').read_text())
        new = json.loads(raw.read_text())
        assert new['scale']==10 and np.isclose(new['mass'], .0115220815776)
        batch = old['siblings'][:2]+new['siblings']
        assert [cell['mu'] for cell in batch]==[.6,.95,.6,.95]
        assert all(cell['recent']==batch[0]['recent'] for cell in batch)
        data.extend(batch)
    return s,data


def run():
    s,data = test_input()
    n = 4*len(s['fit'])
    m = 4*len(s['dev'])
    history = np.array([[p['signals'] for p in cell['probes']] for cell in data],dtype=np.int64)
    endpoints = history[:,:,-1,:3]-history[:,:,0,:3]
    history = history.reshape(len(data),120,10)
    obs = np.array([((v-history[:n])**2).sum(-1).T for v in history[n:]])
    recent = np.array([cell['recent'] for cell in data])
    def d(values):
        a = values.reshape(len(values),-1)
        return np.array([((r-a[:n])**2).sum(-1) for r in a[n:]])
    now = d(recent)
    shell = np.array([[bool(z['reward']) for z in c['choices']] for c in data])
    final = np.array([[z['position'][1] for z in c['choices']] for c in data])
    fine = np.abs(final[:,None,:]-np.array([.18,.21,.24])[None,:,None])<=.009
    checked = 0
    draws = np.random.default_rng(65433).integers(0,m//4,(20000,m//4))
    for name, table in [('original_goal',shell[:,None]),('precision',shell[:,None]&fine)]:
        report = s['results'][name]
        y,actual = table[:n],table[n:]
        controls = dict(history=d(history),recent=np.zeros_like(now),endpoints=d(endpoints),
                        fixed=obs[:,39]+obs[:,79],coverage=obs[:,0]+obs[:,-1],
                        fifo=obs[:,-1]+obs[:,-2],press=obs[:,15]+obs[:,95])
        for label,cost in controls.items():
            np.testing.assert_array_equal(selections(now+cost,y),report['act'][label])
        for key, trail in report['path'].items():
            index = None if key=='None' else int(key)
            rule = 'causal' if index is None else 'advance'
            check_paths(obs,y,now,np.array(trail),np.array(report['act'][rule]),index)
        for label,a in report['act'].items():
            realized = actual[np.arange(m)[:,None],np.arange(table.shape[1]),np.array(a)]
            score = realized.reshape(m//4,-1).mean(-1)*100.
            metric = report['metrics'][label]
            np.testing.assert_allclose(metric['by_family'],score,atol=1e-12,rtol=0)
            limits = np.quantile(score[draws].mean(-1),(.025,.975))
            np.testing.assert_allclose([metric['lo'],metric['hi']],limits,atol=1e-10,rtol=0)
            checked += realized.size
        for i,batch in enumerate(actual.reshape(m//4,4,table.shape[1],16)):
            oracle = batch.any(-1).mean()*100.
            common = batch.sum(0).max(-1).mean()*25.
            shared = all(np.any(np.all(g==g.max(-1,keepdims=True),axis=0)) for g in batch.transpose(1,0,2))
            assert shared == np.isclose(oracle,common)
            np.testing.assert_allclose([report['metrics'][k]['by_family'][i] for k in ('physical','common')],
                                       [oracle,common],atol=1e-10,rtol=0)
    receipt = dict(source=f.sha(Path(__file__)),summary=f.sha(ROOT/'summary.json'),
                   evaluation_actions_checked=checked, matched_families=len(s['fit'])+len(s['dev']),
                   writes_checked=m*(120-2)*(2+4), decisions=m*16, checks='pass')
    with (ROOT/'verification.json').open('x') as out:
        out.write(json.dumps(receipt,indent=2)+'\n')
    print(receipt)


if __name__ == '__main__':
    run()
