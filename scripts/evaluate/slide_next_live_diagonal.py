"""Recheck online calibration and delivery under a shifted material boundary."""

import json
from time import perf_counter

import numpy as np

from scripts.evaluate import slide_next_follow as F

E,L,S,OUT = F.E,F.L,F.S,F.OUT


def main():
    start = perf_counter()
    bank = F.D.load('dev')
    train = F.data('train')
    profile,_ = S.readings(train,train)
    evidence = json.loads((OUT/'diagonal_scores.json').read_text())['recalibrated']
    model = S.Decoder(profile,train,evidence['cfg']['selected'])
    chosen = evidence['logs']['causal']
    order = np.argsort(train['ids'],axis=1)
    sorted_responses = np.take_along_axis(train['probes'],order[:,None,:,None],2)
    edges = np.quantile(sorted_responses[...,0].reshape(-1,16),np.arange(1,8)/8,axis=0)
    e = L.env()
    e.reset(seed=0)
    runs = []
    for i,seed in enumerate(bank['seed']):
        fixture = bank['history'][i,-1]
        for j in range(9):
            def launch(act):
                return F.D.shot(e,bank['state'][i],fixture,bank['fields'][i,j],F.D.slope(seed),act)
            mem = np.empty((1,0),np.uint8)
            for k in bank['ids'][i]:
                tr = launch(E.commands(E.PROBES)[k])
                dx,dy = tr[-1,3:5]-fixture[3:5]
                token = int(k)*16+2*int(np.searchsorted(edges[:,k],dx,side='right'))+int(dy>=0)
                mem = np.column_stack([mem,np.uint8(token)])
                if mem.shape[1] == 3:
                    mem = S.project(model,mem)
            goal = int((seed+j)%8)
            geometry = (fixture[3:5]-fixture[:2])*1000
            act = int(model.predict(mem,geometry[None])[0,:,goal].argmax())
            delivery = launch(E.commands(E.DELIVERY)[act])
            np.testing.assert_array_equal(mem[0],chosen['memory'][i*9+j])
            assert act==chosen['actions'][i*9+j][goal]
            np.testing.assert_array_equal(delivery,bank['traces'][i,j,act])
            runs.append([int(seed),j,goal,act])
        if (i+1)%8==0:
            print(i+1,round(perf_counter()-start,2),flush=True)
    with (OUT/'diagonal_live.json').open('x') as f:
        json.dump(dict(design=L.sha(OUT/'replay.md'),scores=L.sha(OUT/'diagonal_scores.json'),
                       source=L.sha(__file__),verified=runs,seconds=perf_counter()-start,trials=len(runs)*9,
                       calls=model.calls),f)


if __name__=='__main__':
    main()
