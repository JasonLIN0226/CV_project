"""Exact matched training with increasing, shuffled or native retention delay."""
import fcntl
import json
import math
import time

import numpy as np
import torch

from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_warm import load,parse,write_json
from scripts.prepare_data.optimization_pusht_tables import DELAYS
F,DP=B.F,B.DP


def schedule(arm):
    times=np.repeat(DELAYS,6)
    if arm=='shuffled':
        times=np.random.default_rng(20261212).permutation(times)
    elif arm=='native':
        return [0]*30
    elif arm!='increasing':
        raise ValueError(arm)
    return times.tolist()+[0]*6


def subset(d,costs,indices):
    return ({k:v[indices] for k,v in d.items() if k in ('q','actions','p')},
            {k:v[indices] for k,v in costs.items()})


def bank(root,data,ix,meta,delay,device):
    record=torch.load(root.parent/'delay'/f'{delay}.pt',map_location=device,weights_only=True)
    if record['ids']!=data['id'][ix].tolist() or record['reader']!=meta['reader_sha256'] or record['delay']!=delay:
        raise ValueError('Delay table identity mismatch')
    assert torch.isfinite(record['p']).all()
    return record['p'],record['costs']


@torch.no_grad()
def score(model,panels):
    results={}
    for label,(d,costs,marker) in panels.items():
        rows=torch.arange(len(marker),device=marker.device)
        values=torch.cat([B.evaluate(model,d,costs,r,marker[r],1.) for r in rows.split(32)])
        results[label]=values[:,[0,4]].tolist()
    return results


def train(arm,obj,reference,root,out,meta,variant,panels,rows):
    name=f'delay_{arm}_{obj}'
    receipt=out/(name+'.json')
    if receipt.exists():
        return
    dest=root/name
    dest.mkdir(exist_ok=True)
    actor=meta['actor']
    model=F.R.Scorer().to(rows.device)
    torch.manual_seed(actor)
    model.load_state_dict(F.R.Scorer().state_dict())
    init=torch.load(root/f'B1_{obj}'/'epoch_00.pt',map_location=rows.device,weights_only=True)
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v,init[k],rtol=0,atol=0)
    opt=torch.optim.AdamW(model.parameters(),lr=DP.LR,weight_decay=DP.DECAY)
    sched=schedule(arm)
    if arm!='native':
        native,base=variant[0]
        d={**native,'p':native['p'].clone()}
        costs={t:v.clone() for t,v in base.items()}
        replay=B.capture(model,d,costs,rows[:DP.BATCH],obj=='dense')
        previous=None
    history=[]
    started=time.monotonic()
    for step in range(31):
        delay=sched[step-1] if step else None
        if arm=='native':
            model.load_state_dict(torch.load(root/f'B1_{obj}'/f'epoch_{step:02d}.pt',map_location=rows.device,weights_only=True))
        elif step:
            if previous!=delay:
                x,c=variant[delay]
                d['p'].copy_(x['p'])
                for t in costs:
                    costs[t].copy_(c[t])
                previous=delay
            gen=torch.Generator().manual_seed(actor+1000*(step-1))
            order=torch.randperm(len(rows),generator=gen).to(rows.device)
            for r in order.split(DP.BATCH):
                loss=replay(r,1.)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            if not torch.isfinite(loss):
                raise ValueError('Training failed')
        if arm!='native':
            F.atomic_save(model.state_dict(),dest/f'epoch_{step:02d}.pt')
        current=score(model,panels)
        if arm=='native' or step==0:
            np.testing.assert_allclose(np.mean(current['native'],axis=0),
                                       np.asarray(reference['history'][step]['mean'])[[0,4]],rtol=3e-5,atol=2e-5)
        history.append(dict(epoch=step,delay=delay,**current))
        if step%6==0:
            print(name,step,delay,np.mean(current['native'],axis=0)[1],time.monotonic()-started,flush=True)
    info=dict(**meta,arm=arm,objective=obj,schedule=sched,history=history,updates=1350,
              elapsed=time.monotonic()-started,reused_native_training=arm=='native',
              original_training_seconds=reference['seconds'] if arm=='native' else None)
    write_json(receipt,info)


def main():
    args=parse().parse_args()
    root,out,directory,data,d,ix,valid,meta=load(args)
    device=d['q'].device
    assert device.type=='cuda' and len(ix)%DP.BATCH==0
    refs={obj:json.loads((out/f'B1_{obj}.json').read_text()) for obj in ('terminal','dense')}
    for r in refs.values():
        assert r['complete'] and r['reader_sha256']==meta['reader_sha256'] and r['actor']==args.actor
        assert (r['gpu'],r['torch'],r['cuda'])==(torch.cuda.get_device_name(),meta['torch'],str(torch.version.cuda))
    costs=DP.tables(directory,data,device)
    rows=torch.arange(len(ix),device=device)
    variant={0:subset(d,costs,ix)}
    for delay in DELAYS:
        p,c=bank(root,data,ix,meta,delay,device)
        variant[delay]=({**variant[0][0],'p':p},c)
        assert p.shape==variant[0][0]['p'].shape
        assert all(c[t].shape==variant[0][1][t].shape for t in costs)
    dv,cv=subset(d,costs,valid)
    p,c=bank(root,data,valid,meta,'long',device)
    marker=torch.as_tensor(data['marker'][valid],device=device)
    long_marker=torch.zeros_like(marker)
    long_marker[:,:3]=True
    panels={'native':(dv,cv,marker),'long':({**dv,'p':p},c,long_marker)}
    meta.update(gpu=torch.cuda.get_device_name(),cuda=str(torch.version.cuda),
                ids=data['id'][valid].tolist(),family=data['family'][valid].tolist(),
                states_per_epoch=sum(math.comb(t-F.P.R,2)*int((data['q'][ix]>=t).sum()) for t in costs),
                padded_states_per_epoch=len(ix)*sum(math.comb(t-F.P.R,2) for t in costs),
                cached_calls_per_schedule=refs['terminal']['table_calls'],temperature=1.,
                policies=['stochastic','greedy'],metrics=['final','early','retention'])
    with (root/'curriculum.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for obj,r in refs.items():
            for arm in ('native','increasing','shuffled'):
                train(arm,obj,r,root,out,meta,variant,panels,rows)
                torch.cuda.empty_cache()


if __name__=='__main__':
    main()
