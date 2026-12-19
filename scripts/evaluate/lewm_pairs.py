"""Every legal pair at two cadences under the same matched full-rate LeWM adapter."""
from pathlib import Path
import json
import os
import time

import numpy as np
import torch

from scripts.evaluate import lewm_pairs_schedule as search
from scripts.evaluate.lewm_rate_sibling import crossed

ev,rate = search.ev,search.rate
STREAMS = ('native','rate')
RULES = ('episode','family','fixed','fifo')


def schedule(out):
    source = rate.sha(Path(search.__file__))
    training = {}
    hashes = {}
    for seed in ev.le.SEEDS:
        path = out/f'schedule_{seed}.json'
        r = json.loads(path.read_text())
        assert r['script']==source and r['seed']==seed
        assert r['protocol']==rate.sha(out/'protocol.md') and r['episodes']==2160
        training[seed] = r
        hashes[seed] = rate.sha(path)
    fixed = {}
    for stream in STREAMS:
        counts = {v[stream]['positions'] for v in training.values()}
        assert len(counts)==1
        width = counts.pop()
        pairs = torch.triu_indices(width,width,1).T
        risk = np.stack([v[stream]['mse'] for v in training.values()])
        assert risk.shape==(3,len(pairs)) and np.isfinite(risk).all()
        ix = int(risk.mean(0).argmin())
        fixed[stream] = dict(ordinals=pairs[ix].tolist(),width=width,
                             calibration_calls=sum(v[stream]['calls'] for v in training.values()),
                             train_mean=float(risk[:,ix].mean()))
    return dict(fixed=fixed,receipts=hashes,heads={k:v['weights'] for k,v in training.items()})


def parts(err):
    families = err.double().reshape(32,3,-1)
    average = families.mean(1,keepdim=True)
    state = torch.stack((average.square().mean((1,2)),
                         (families-average).square().mean((1,2))),dim=1)
    torch.testing.assert_close(state.sum(1),families.square().mean((1,2)))
    return state


def pair_errors(head,x,q,ctx,p,y,order,select):
    rows = torch.arange(len(q))
    a = torch.triu_indices(order.shape[1],order.shape[1],1).T
    assert torch.equal(order,order[::3].repeat_interleave(3,0))
    assert torch.equal(q,q[::3].repeat_interleave(3))
    count = (order>=0).sum(1)
    uniform = torch.zeros(32,2,dtype=torch.float64)
    score = torch.full((len(rows),len(a)),torch.inf,dtype=torch.float64)
    chosen = {rule:torch.zeros(len(rows),dtype=torch.long) for rule in RULES}
    candidate_errors = {rule:torch.empty(len(rows),192) for rule in RULES}
    n = 0
    begin = time.perf_counter()
    global_pair = torch.tensor(select)
    for start in range(0,len(rows),3):
        idx = rows[start:start+3]
        valid = order[start,a[:,1]]>=0
        cols = torch.where(valid)[0]
        pairs = a[cols]
        r = idx.repeat_interleave(len(cols))
        ids = order[idx][:,pairs].reshape(-1,2)
        vals = []
        for i,j in zip(r.split(1024),ids.split(1024)):
            vals.append(search.residuals(head,x,q,ctx,p,y,i,j))
        e = torch.cat(vals).reshape(3,len(cols),192)
        err = e.double()
        risk = err.square().mean(2)
        score[idx[:,None],cols] = risk
        mean = err.mean(0)
        uniform[start//3,0] = mean.square().mean()
        uniform[start//3,1] = (err-mean).square().mean()
        fixed = torch.where((pairs==global_pair).all(1))[0]
        assert len(fixed)==1
        pick = {'episode':risk.argmin(1),'family':risk.mean(0).argmin().repeat(3),
                'fixed':fixed.repeat(3),'fifo':torch.full((3,),len(cols)-1)}
        for label,j in pick.items():
            chosen[label][idx] = cols[j]
            candidate_errors[label][idx] = e[torch.arange(3),j]
        n += len(r)
    timing = time.perf_counter()-begin
    assert n==int((count*(count-1)//2).sum()) and n==int(torch.isfinite(score).sum())
    np.testing.assert_allclose(uniform.sum(1).numpy(),
        np.array([z[torch.isfinite(z)].mean().item() for z in score.reshape(32,-1)]),atol=1e-12,rtol=0)
    raw = dict(pair_loss=score.numpy(),pair_ordinals=a.numpy(),writes=order.numpy())
    data = dict(uniform=uniform)
    eligible = order>=0
    data['archive'] = parts(search.residuals(head,x,q,ctx,p,y,rows,order))
    other = [rows.reshape(32,3).roll(k,1).flatten() for k in (1,2)]
    for label,choice in chosen.items():
        ids = order.gather(1,a[choice])
        assert (ids>=0).all()
        if label!='episode':
            assert torch.equal(ids,ids[::3].repeat_interleave(3,0))
        if label=='fifo':
            assert torch.equal(ids,order.gather(1,count[:,None]-torch.tensor([2,1])))
        err = candidate_errors[label]
        data[label] = parts(err)
        swaps = [p+head(ctx,crossed(x,q,ids,who,True))-y for who in other]
        data[label+'_swap'] = torch.stack([parts(v) for v in swaps]).mean(0)
        raw[label+'_selected'] = choice.numpy()
        raw[label+'_ids'] = ids.numpy()
        raw[label+'_errors'] = err.numpy()
        raw[label+'_cross'] = torch.stack(swaps).numpy()
    min_eps = data['episode'].sum(1)
    shared = data['family'].sum(1)
    assert (min_eps<=shared+1e-12).all()
    for name in ('fixed','fifo','uniform'):
        assert (shared<=data[name].sum(1)+1e-12).all()
    return data,raw,dict(pairs=n,archive=len(q),interventions=2*len(q)*len(RULES),pair_seconds=timing)


def latency(model,batch):
    base,x,q,tab = batch
    row = torch.tensor([0])
    _,ctx,p,y = ev.le.read(base,row,1)
    ids = tab['rate'][q[:1],:2]
    memory = rate.memory(x,row,q[:1],ids)
    elapsed = []
    for _ in range(55):
        start = time.perf_counter()
        p+model(ctx,memory)
        elapsed.append(1000*(time.perf_counter()-start))
    return float(np.median(elapsed[5:]))


@torch.inference_mode()
def main():
    out = search.output()
    report,arrays = out/'evaluation.json',out/'pairs.npz'
    if report.exists() or arrays.exists():
        raise FileExistsError(report)
    begin = time.perf_counter()
    fixed = schedule(out)
    lock = out/'fixed.json'
    text = json.dumps(fixed,allow_nan=False,indent=2)+'\n'
    if lock.exists():
        assert lock.read_text()==text
    else:
        with lock.open('x') as f:
            f.write(text)
    batch = rate.data('validation')
    base,x,q,tabs = batch
    rows = torch.arange(len(q))
    _,ctx,p,y = ev.le.read(base,rows,1)
    mask = torch.full((len(q),2),-1)
    assert len(q)==96
    _,old,_,parent = rate.locations()
    summary = dict(job=os.environ['SLURM_JOB_ID'],source=rate.sha(Path(__file__)),
                   swapped=rate.sha(Path(crossed.__code__.co_filename)),
                   protocol=rate.sha(out/'protocol.md'),fixed=rate.sha(lock),
                   parent=rate.sha(parent/'matched.json'),torch=str(torch.__version__),
                   threads=torch.get_num_threads(),seeds={})
    components = {}
    raw = {'q':q.numpy()}
    maxdelta = 0.
    with np.load(parent/'matched.npz',allow_pickle=False) as reference:
        for i,seed in enumerate(ev.le.SEEDS):
            models,hashes = ev.adapters('matched',seed)
            head = models['rate']
            assert fixed['heads'][seed]==hashes['rate']
            assert not any(z.requires_grad for z in head.parameters())
            info = dict(head=hashes['rate'],pair_latency_ms=latency(head,batch),controls=2*len(q))
            results = dict(A0=parts(p-y),empty=parts(search.residuals(models['empty'],x,q,ctx,p,y,rows,mask)),
                           mask=parts(search.residuals(head,x,q,ctx,p,y,rows,mask)))
            for key in STREAMS:
                order = tabs[key][q]
                order = order[:,:(order>=0).sum(1).max()]
                np.testing.assert_array_equal(order.numpy(),reference[f'terminal_{key}_order'])
                data,records,info[key] = pair_errors(head,x,q,ctx,p,y,order,fixed['fixed'][key]['ordinals'])
                results.update({key+'_'+k:v for k,v in data.items()})
                raw.update({f'{seed}_{key}_{k}':v for k,v in records.items()})
            assert (results['rate_episode'].sum(1)<=results['native_episode'].sum(1)+1e-6).all()
            assert (results['rate_family'].sum(1)<=results['native_family'].sum(1)+1e-6).all()
            for k,a in dict(A0='A0',empty='empty',mask='rate_mask',rate_archive='rate_full',
                            rate_fifo='rate_fifo',rate_uniform='rate_uniform').items():
                old_score = reference['terminal_score_'+a][i].reshape(32,3).mean(1)
                delta = np.abs(results[k].sum(1).numpy()-old_score).max()
                assert delta<1e-7
                maxdelta = max(maxdelta,float(delta))
            info['mse'] = {k:float(v.sum(1).mean()) for k,v in results.items()}
            summary['seeds'][seed] = info
            for k,v in results.items():
                components.setdefault(k,[]).append(v.numpy())
            print(seed,info)
    raw.update({'components_'+k:np.stack(v) for k,v in components.items()})
    np.savez_compressed(arrays,**raw)
    summary.update(array=rate.sha(arrays),maximum_control_difference=maxdelta,seconds=time.perf_counter()-begin)
    with report.open('x') as f:
        f.write(json.dumps(summary,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
