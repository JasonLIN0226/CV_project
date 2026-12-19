"""Separate compact recurrent systems control for split-track calibration."""

import json
from pathlib import Path

import numpy as np

from scripts.evaluate import physical_fetch_gru as G
from scripts.evaluate import slide_next_score as S

OUT,L = S.OUT,S.L


def main():
    G.torch.set_num_threads(1)
    base = json.loads((OUT/'scores.json').read_text())
    assert base['source']==L.sha(S.__file__)
    a,b = S.data('train'),S.data('dev')
    _, tr = S.readings(a,a)
    _, x = S.readings(a,b)
    y = S.responses(b)
    raw,logs = {},{}
    for seed in S.SEEDS:
        result = G.fit(tr,S.responses(a),x,seed,60)
        acts = result.pop('decisions')
        state = result.pop('state')
        result.pop('scores')
        logs[str(seed)] = dict(**result,actions=acts.tolist(),memory=state.tolist())
        key = 'gru_'+str(seed)
        raw[key] = S.family(S.achieved(y,acts))
        for side,delta in S.field_swaps(y,acts).items():
            raw[key+'_'+side] = delta
        print(key,100*raw[key].mean(),flush=True)
    for term in ('','_requested','_opposite'):
        raw['gru'+term] = np.mean([raw['gru_'+str(seed)+term] for seed in S.SEEDS],axis=0)
    for name in ('causal','full','best_subset','state',base['best']):
        raw[name+'_vs_gru'] = np.array(base['scores'][name]['families'])-raw['gru']
    stats = S.bootstrap(raw)
    result = dict(logs=logs, scores=stats, source=L.sha(__file__), controller=L.sha(Path(G.__file__)),
                  previous=L.sha(OUT/'scores.json'))
    with (OUT/'gru.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
    print('GRU',S.rates(raw))


if __name__=='__main__':
    main()
