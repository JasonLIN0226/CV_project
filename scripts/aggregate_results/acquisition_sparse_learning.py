"""Replay the six v5c training programs before reading training-only marker times."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_scorer import acquisition_sparse_terminal_cpu as T

L,R=T.L,T.R
SEEDS=tuple(R.A.SEEDS)
ARMS=('cold4','final4')
OUT=L.OUT
CACHE=L.CACHE
EPOCHS=30


def replay(arm,seed):
    torch.set_num_threads(1)
    fitting=R.guards()
    signature=CACHE/f'{arm}_v5c_{seed}.json'
    fit=json.loads(signature.read_text())
    sig=fit['signature']
    assert (sig['arm'],sig['seed'],sig['version'],sig['torch'])==(arm,seed,'v5c',str(torch.__version__))
    assert all(R.A.sha(R.ROOT/f)==h for f,h in sig['source'].items())
    device=torch.device('cpu')
    root,base,adapter,meta=R.package(L.WORK,'v5c',seed,device)
    data,targets=R.batch(L.WORK,'v5c','train',root,base,adapter,device)
    assert sig['train']==targets and sig['world']==meta['checkpoint_sha256']['reader.pt']
    torch.manual_seed(sig['actor'])
    net=R.F.R.Scorer()
    assert R.X.digest(torch.cat([p.detach().flatten() for p in net.parameters()]))==sig['initial']
    original=R.Z.SparseBatch if arm=='cold4' else T.OnlyFinal
    traces=[]

    class Recording(original):
        def _price(self,rows,step,memory,counts):
            result=super()._price(rows,step,memory,counts)
            traces.append((rows.numpy().copy(),step.numpy().astype(np.int16),memory.numpy().astype(np.uint8)))
            return result

    stream=Recording(data.d,data.y,data.b,base,adapter)
    assert int(stream.stops.max())<255
    info=R.fit(net,stream,sig['actor'],4,EPOCHS)
    for name,value in fit['train'].items():
        if name!='seconds':
            assert info[name]==value,name
    file=signature.with_suffix('.pt')
    assert R.A.sha(file)==fit['checkpoint']
    state=R.A.load(file,device)
    assert all(torch.equal(v,state[k]) for k,v in net.state_dict().items())
    assert len(traces)==1350
    fitting[0]=False
    source='acquisition_delay_20261213/v5c/diagnostic_train'
    marker=L.WORK/(source+'.pt')
    digest=R.A.sha(marker)
    assert digest==json.loads((R.ROOT/'runs'/(source+'.json')).read_text())['sha256']
    diag=R.A.load(marker,device)
    assert torch.equal(diag['q'],data.stops)
    marks=diag['native'].numpy()
    assert marks.shape==(2880,3) and (np.diff(marks,axis=1)==1).all()
    final=data.stops.numpy()
    curve=[]
    indices=[]
    for rows,step,pair in traces:
        t=step+R.F.FIRST
        hit=((pair>=marks[rows,0,None,None])&(pair<=marks[rows,-1,None,None])).any(-1)
        at_end=final[rows]==t
        assert at_end.sum()==64 and hit.shape==(len(rows),4)
        k=hit[at_end].sum(-1)
        indices.append(rows[at_end])
        stats=dict(final=int(k.sum()),any=int((k>0).sum()),vary=int(((k>0)&(k<4)).sum()))
        for lag in (0,8,16,32):
            subset=t==marks[rows,-1]+R.A.R+lag
            assert subset.sum()==64
            stats[str(lag)]=int(hit[subset].sum())
        curve.append(stats)
    order=np.stack(indices).reshape(30,-1)
    assert np.all(np.sort(order,axis=1)==np.arange(2880))
    result=dict(arm=arm,seed=seed,fit=R.A.sha(signature),selector=fit['checkpoint'],
                marker=digest,code=R.A.sha(Path(__file__)),order=R.X.digest(torch.tensor(order)),curve=curve)
    path=CACHE/f'learn_{arm}_{seed}.json'
    R.X.write_json(path,result)
    print('Verified',path,flush=True)


def main():
    results={}
    lines=['# Actual cue survival during sampled training','',
           '[Post hoc plan](learning_plan.md) · [Initial policy](exposure.md) · [Matched feedback outcomes](terminal.md)','',
           'The recorded frame indices reproduced six CPU runs on the distractor training split. Every epoch loss, cumulative work count and final parameter tensor matched before marker labels were opened. Each optimizer step sampled four paths for each of 64 histories. An epoch has 45 steps. A hit means a marked frame was in a historical slot at the last forecast. The first mixed group contains at least one hit and one miss among four draws.','',
           '| Training | World model seed | First step with hit | First mixed group step | Final hit %, epochs 1 / 2 / 5 / 15 / 30 |',
           '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        for seed in SEEDS:
            row=json.loads((CACHE/f'learn_{arm}_{seed}.json').read_text())
            assert row['code']==R.A.sha(Path(__file__)) and row['arm']==arm and row['seed']==seed
            results[f'{arm}_{seed}']=row
            if arm=='final4':
                assert row['order']==results[f'cold4_{seed}']['order']
            curve=row['curve']
            def first(k):
                return next((i for i,p in enumerate(curve,1) if p[k]),'none')
            rate=np.array([m['final'] for m in curve]).reshape(EPOCHS,45).mean(1)/256
            epochs=' / '.join(f'{100*rate[e-1]:.2f}' for e in (1,2,5,15,30))
            lines.append(f"| {'Mixed' if arm=='cold4' else 'Terminal'} | {seed} | {first('final')} | {first('vary')} | {epochs} |")
    lines+=['','## Where the marker was still present','',
            'Averages across three fits. Lags count decisions after the last marked frame first became eligible. The last column counts groups of four paths where a comparison between final hits and misses was possible.','',
            '| Training | Epoch | At offer % | +8 | +16 | +32 | Last query | Any final hit, % of groups | Mixed, % of groups |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for e in (1,2,5,15,30):
            rows=[r for seed in SEEDS for r in results[f'{arm}_{seed}']['curve'][45*(e-1):45*e]]
            rates=' | '.join(f"{100*np.mean([r[k] for r in rows])/(64 if k in ('any','vary') else 256):.2f}"
                             for k in ('0','8','16','32','final','any','vary'))
            lines.append(f"| {'Mixed' if arm=='cold4' else 'Terminal'} | {e} | {rates} |")
    lines+=['','These counts describe the draws under an evolving policy. Before the first hit, terminal feedback cannot directly compare final retention of the marker against its absence. A shared selector can still update from differences between unmarked pairs. Both marker hits and misses can have unequal costs for other reasons. The timing evidence cannot attribute learning to a particular gradient.','']
    from scripts.aggregate_results.acquisition_sparse import save
    text='\n'.join(lines)
    save(OUT/'learning.json',json.dumps(results,allow_nan=False))
    save(OUT/'learning.md',text)
    print(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--task',type=int,choices=range(6))
    args=parser.parse_args()
    if args.task is None:
        main()
    else:
        replay(ARMS[args.task//3],SEEDS[args.task%3])
