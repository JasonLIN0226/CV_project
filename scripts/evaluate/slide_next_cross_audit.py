"""Check the crossed policies by direct trial scoring, independent of batched forecast calls."""

import json
from itertools import product
import numpy as np

from scripts.evaluate import slide_next_follow as F
from scripts.evaluate import slide_next_audit as A

OUT,L = F.OUT,F.L


def direct(train,test,archive,weights):
    dx = train['probes'][...,0]
    order = train['ids'].argsort(1)
    ordered = np.take_along_axis(dx,order[:,None],2)
    thresholds = np.quantile(ordered.reshape(-1,16),np.arange(1,8)/8,axis=0)
    levels = (ordered.reshape(-1,16,1)>=thresholds.T).sum(2)
    errors = (levels[:,np.arange(256)//16].T-(np.arange(256)[:,None]%16)//2)**2
    geometry = train['geometry'].repeat(9,0)
    y = train['y'].reshape(-1,16,8)
    masks = []
    for mode in ('split','joint'):
        index = np.arange(256)[:,None]//128 == np.arange(16)//8
        masks.append(index if mode=='split' else np.ones_like(index))
    def predict(mem,split,geom=None):
        total = np.zeros((16,432))
        for t in mem:
            total += masks[0 if split else 1][t,:,None]*errors[t]
        if geom is not None:
            total += ((geometry-geom)**2).sum(1)
        w = np.exp(-.5*(total-total.min(1)[:,None]))
        return np.einsum('ij,jig->ig',w,y) / w.sum(1)[:,None]
    outcomes = {}
    for writer in ('split','joint'):
        split = writer=='split'
        for i,j in np.ndindex((32,9)):
            row = 9*i+j
            mem = []
            for k,t in enumerate(test['ids'][i]):
                x,side = test['probes'][i,j,k,:2]
                token = int(t)*16+2*int(np.searchsorted(thresholds[:,t],x,side='right'))+int(side>=0)
                mem.append(token)
                if len(mem)==3:
                    truth = predict(mem,split)
                    candidate = [mem[:d]+mem[d+1:] for d in range(3)]
                    score = [truth[predict(m,split).argmax(0),np.arange(8)].sum() for m in candidate]
                    mem = candidate[np.argmax(score)]
            np.testing.assert_array_equal(mem,archive['memory'][writer][row])
            for method in ('split','joint'):
                key = writer+'_'+method
                act = predict(mem,method=='split',test['geometry'][i]).argmax(0)
                np.testing.assert_array_equal(act,archive['choices'][key][row])
                outcomes.setdefault(key,np.zeros((32,9,8),float))[i,j] = test['y'][i,j,act,np.arange(8)]
    interaction = outcomes['split_split']+outcomes['joint_joint']-outcomes['joint_split']-outcomes['split_joint']
    overlaps = {}
    for key,value in outcomes.items():
        A.check(key,archive['stats'],value.mean((1,2)),weights)
    for key in ('split','joint'):
        m = np.array(archive['memory'][key]).reshape(32,9,2)
        both = m[:,:,0]//128 != m[:,:,1]//128
        change = outcomes[key+'_joint']-outcomes[key+'_split']
        overlaps[key] = {str(flag):dict(n=int((both==flag).sum()),read_gain=change[both==flag].mean())
                         for flag in (False,True)}
    A.check('interaction',archive['stats'],interaction.mean((1,2)),weights)
    return interaction.mean((1,2)),overlaps


def main():
    doc = json.loads((OUT/'cross.json').read_text())
    draws = np.random.default_rng(191223).integers(0,32,size=(20000,32))
    weights = np.asarray([np.bincount(d,minlength=32)/32 for d in draws])
    a,first = direct(F.S.data('train'),F.S.data('dev'),doc['straight'],weights)
    b,second = direct(F.data('train'),F.data('dev'),doc['tilted'],weights)
    A.check('interaction',doc['differences'],b-a,weights)
    record = dict(source=L.sha(__file__),inputs=L.sha(OUT/'cross.json'),straight=first,tilted=second,
                  final_pairs=32*9*2*2, actions=32*9*2*4*8)
    print(record)
    with (OUT/'cross_audit.json').open('x') as dest:
        json.dump(record,dest)


if __name__=='__main__':
    main()
