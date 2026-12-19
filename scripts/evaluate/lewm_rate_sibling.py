"""Check forecasts under same-family, same-time early content swaps at the terminal query."""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from scripts.evaluate import lewm_rate as ev

rate = ev.rate


def crossed(x,t,ids,who,early):
    idx = torch.arange(len(t))
    z,mask = rate.memory(x,idx,t,ids)
    foreign,eligible = rate.memory(x,who,t[who],ids)
    assert torch.equal(mask,eligible)
    assert torch.equal(z[:,:,-1],foreign[:,:,-1])
    use = mask & ((ids<t[:,None]-10)==early)
    return torch.where(use[:,:,None],foreign,z),mask


def centered(z):
    y = z.double().reshape(32,3,-1)
    return y-y.mean(1,keepdim=True)


def stat(v):
    return v.square().mean((1,2))


def summarize(records,visible):
    all_cases = np.ones(len(visible),dtype=bool)
    groups = dict(all=all_cases,recovered=~visible,visible=visible)
    summary = {}
    for name,metrics in records.items():
        summary[name] = {}
        for key,values in metrics.items():
            v = np.stack(values).mean(0)
            summary[name][key] = {group:ev.interval(v[idx]) for group,idx in groups.items()}
    return summary


@torch.inference_mode()
def evaluation(mode,batch):
    _,old,_,out = rate.locations()
    info = json.loads((out/f'{mode}.json').read_text())
    raw = out/f'{mode}.npz'
    assert info['array']==rate.sha(raw) and info['protocol']==rate.sha(out/'protocol.md')
    assert info['source']==rate.sha(Path(ev.__file__)) and info['utilities']==rate.sha(Path(rate.__file__))
    base,x,q,tables = batch
    assert torch.equal(q,q[::3].repeat_interleave(3))
    rows = torch.arange(len(q))
    _,ctx,p,y = ev.le.read(base,rows,1)
    context_diff = (ctx-ctx[::3].repeat_interleave(3,0)).abs().max().item()
    assert context_diff<1e-3
    sy = centered(y)
    donors = [rows.view(32,3).roll(k,1).flatten() for k in (1,2)]
    visible,_ = ev.exposed(batch,old)
    archive,records = {},{}
    maxdelta = 0.
    n = 0
    with np.load(raw,allow_pickle=False) as z:
        for i,seed in enumerate(ev.le.SEEDS):
            models,hashes = ev.adapters(mode,seed)
            assert hashes==info['heads'][str(seed)]
            for stream in ('native','rate'):
                model = models[stream]
                order = torch.from_numpy(z[f'terminal_{stream}_order'])
                valid = (order>=0).sum(1)[:,None]
                cases = dict(full=order,fifo=order.gather(1,valid-torch.tensor([2,1])),
                    endpoints=torch.column_stack((order[:,0],order.gather(1,valid-1)[:,0])),
                    diverse=torch.from_numpy(z[f'terminal_{stream}_diverse']))
                for rule,ids in cases.items():
                    key = stream+'_'+rule
                    original = p+model(ctx,rate.memory(x,rows,q,ids))
                    pe = centered(original)
                    score = (original-y).double().square().mean(1)
                    delta = np.abs(score.numpy()-z['terminal_score_'+key][i]).max()
                    assert delta<1e-7
                    maxdelta = max(maxdelta,float(delta))
                    aligned = (pe*sy).mean((1,2))
                    recovered = 2*aligned-stat(pe)
                    torch.testing.assert_close(recovered,stat(sy)-stat(pe-sy),rtol=1e-10,atol=1e-12)
                    measures = dict(variance=stat(pe),covariance=aligned,centered_gain=recovered)
                    for label in ('early','late'):
                        errors = []
                        for who in donors:
                            inputs = crossed(x,q,ids,who,label=='early')
                            pred = p+model(ctx,inputs)
                            errors.append((pred-y).double().square().mean(1))
                        loss = torch.stack(errors).mean(0)
                        measures['correct_minus_'+label] = (score-loss).reshape(32,3).mean(1)
                    n += len(y)*5
                    for k,v in measures.items():
                        records.setdefault(key,{}).setdefault(k,[]).append(v.numpy())
    for key,values in records.items():
        archive.update({mode+'_'+key+'_'+k:np.stack(v) for k,v in values.items()})
    result = dict(main=rate.sha(out/f'{mode}.json'),calls=n,max_original_difference=maxdelta,
                  maximum_recent_input_difference=context_diff,target_variance=ev.interval(stat(sy).numpy()),
                  results=summarize(records,visible))
    return result,archive


def main():
    _,_,_,out = rate.locations()
    report = out/'sibling.json'
    saved = out/'sibling.npz'
    if saved.exists() or report.exists():
        raise FileExistsError(report)
    start = time.perf_counter()
    batch = rate.data('validation')
    records = {}
    meta = dict(job=os.environ['SLURM_JOB_ID'],script=rate.sha(Path(__file__)),plan=rate.sha(out/'sibling_plan.md'))
    for mode in ('archived','matched'):
        meta[mode],raw = evaluation(mode,batch)
        records.update(raw)
        print(mode,meta[mode]['results']['rate_full'])
    np.savez_compressed(saved,**records)
    meta.update(data=rate.sha(saved),seconds=time.perf_counter()-start)
    with report.open('x') as f:
        f.write(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
