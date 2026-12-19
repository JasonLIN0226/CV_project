"""Run irreversible writes with live physical measurements in FetchSlide."""

import json
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next_score as S

E,L,OUT = S.env,S.L,S.OUT


def live(e, state, start, surface, probes, edges, model, goal):
    memory = []
    for k in probes:
        trajectory = E.shot(e,state,start,surface,E.commands(E.PROBES)[k])
        dx,dy = trajectory[-1,3:5]-start[3:5]
        quantile = int(np.searchsorted(edges[:,k],dx,side='right'))
        token = np.uint8(16*int(k) + 2*quantile + int(dy>=0))
        if len(memory)==2:
            memory = list(S.project(model,np.asarray([memory+[token]],np.uint8))[0])
        else:
            memory.append(token)
    stored = np.array(memory,np.uint8)
    pose = (start[3:5]-start[:2])*1000
    action = int(model.predict(stored[None],pose[None])[0,:,goal].argmax())
    trajectory = E.shot(e,state,start,surface,E.commands(E.DELIVERY)[action])
    return stored, action, trajectory


def main():
    started = perf_counter()
    bank = E.load('dev')
    train = S.data('train')
    profile,_ = S.readings(train,train)
    cfg = json.loads((OUT/'fit.json').read_text())
    assert cfg['inputs']==S.receipt()
    model = S.Decoder(profile,train,cfg['selected'])
    selected = json.loads((OUT/'scores.json').read_text())['logs']['causal']
    sorted_obs = np.take_along_axis(train['probes'],train['ids'].argsort(1)[:,None,:,None],axis=2)
    edges = np.quantile(sorted_obs[...,0].reshape(-1,16),np.arange(1,8)/8,axis=0)
    e = L.env()
    e.reset(seed=0)
    runs = []
    for n,seed in enumerate(bank['seed']):
        for j in range(9):
            goal = int((seed+j)%8)
            stored,action,trace = live(e,bank['state'][n],bank['history'][n,-1],bank['fields'][n,j],
                                       bank['ids'][n],edges,model,goal)
            np.testing.assert_array_equal(stored,selected['memory'][9*n+j])
            assert action == selected['actions'][9*n+j][goal]
            np.testing.assert_array_equal(trace,bank['traces'][n,j,action])
            runs.append([int(seed),j,goal,action])
        if (n+1)%8==0:
            print(n+1,round(perf_counter()-started,2),flush=True)
    with (OUT/'live.json').open('x') as f:
        json.dump(dict(design=L.sha(OUT/'replay.md'), data=L.sha(OUT/'scores.json'), source=L.sha(__file__),
                       verified=runs, seconds=perf_counter()-started, trials=len(runs)*9,
                       calls=model.calls),f)


if __name__=='__main__':
    main()
