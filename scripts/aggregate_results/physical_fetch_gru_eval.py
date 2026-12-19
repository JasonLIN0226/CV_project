"""Two-byte recurrent controls, run on the local Torch CPU environment."""
import json
import sys

import numpy as np
from scripts.aggregate_results import physical_fetch_controls as C
from scripts.evaluate import physical_fetch_gru as G


def score(a,b,seed,order=None):
    tx,dx=(C.tokens(d,seq) for d,seq in zip((a,b),order or [None,None]))
    result=G.fit(tx,a['success'].reshape(len(tx),16,-1),dx,seed=seed)
    p=result.pop('decisions')
    y=b['success'].reshape(len(dx),16,-1)
    success=np.take_along_axis(y,p[:,None],1)[:,0]
    result.pop('scores')
    result['state']=result['state'].tolist()
    result['decisions']=p.tolist()
    return result,success.reshape(-1,6,5).mean((1,2))


def main(which):
    a,b=(C.load(which,s) for s in ('train','dev'))
    by_seed={}
    scores={}
    for seed in (17,29,43):
        by_seed[seed],scores[seed]=score(a,b,seed)
        print(which,seed,scores[seed].mean(),flush=True)
    scores['average']=np.mean(list(scores.values()),axis=0)
    scores['recent']=np.asarray(json.loads((C.OUT/f'{which}_controls.json').read_text())['scores']['recent']['families'])
    result=dict(results=C.summarize(scores),fits=by_seed,source=C.F.sha(__file__),code=C.F.sha(G.__file__))
    with (C.OUT/f'{which}_gru.json').open('x') as f:
        json.dump(result,f,allow_nan=False)


if __name__=='__main__':
    for name in sys.argv[1:]:
        main(name)
