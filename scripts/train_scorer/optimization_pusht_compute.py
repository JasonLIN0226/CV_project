"""Extend B1 from its own optimizer state to match B3's total selector linear operations."""
import json
import math
import time

import torch

from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_warm import load, parse, write_json

F,DP=B.F,B.DP


def matching(teacher,last,width=256):
    first=F.R.FEAT*width
    hidden=width**2
    forward=3*(first+3*hidden+width)
    training=3*(2*first+9*hidden+3*width)
    warm=teacher['scored_training_pools']*training+teacher['scored_prefix_pools']*forward
    dp=sum((t-F.P.R+1)*(2*first+9*hidden)+9*width*math.comb(t-F.P.R,2)
           for t in range(F.FIRST,last+1))
    per_step=DP.BATCH*dp
    extra=round(warm/per_step)
    assert abs(warm-extra*per_step)<=per_step/2
    return dict(teacher_mac=warm,dp_step_mac=per_step,additional_steps=extra,
                matched_mac=(1350+extra)*per_step,warm_and_fit_mac=warm+1350*per_step)


def main():
    args=parse().parse_args()
    root,out,directory,data,d,train,dev,meta=load(args)
    device=d['q'].device
    if device.type!='cuda':
        raise RuntimeError('Match the B1 accelerator')
    ids=torch.as_tensor(train,device=device)
    val=torch.as_tensor(dev,device=device)
    marker=torch.as_tensor(data['marker'][dev],device=device)
    costs=DP.tables(directory,data,device)
    for obj in ('terminal','dense'):
        target=out/f'compute_{obj}.json'
        if target.exists():
            continue
        teacher=json.loads((out/f'warm_{obj}.json').read_text())
        b1=json.loads((out/f'B1_{obj}.json').read_text())
        b3=json.loads((out/f'B3_{obj}.json').read_text())
        for receipt in (b1,b3):
            if (receipt['gpu'],receipt['torch'],receipt['reader_sha256'],receipt['actor'])!=(
                    torch.cuda.get_device_name(),str(torch.__version__),meta['reader_sha256'],args.actor):
                raise ValueError('Different hardware, software or inputs')
        match=matching(teacher,max(costs))
        state=torch.load(root/f'B1_{obj}'/'resume.pt',map_location='cpu',weights_only=True)
        assert len(state['history'])==31 and state['metadata']==b1['metadata']
        model=F.R.Scorer().to(device)
        model.load_state_dict(state['model'])
        opt=torch.optim.AdamW(model.parameters(),lr=DP.LR,weight_decay=DP.DECAY)
        opt.load_state_dict(state['optimizer'])
        replay=B.capture(model,d,costs,ids[:DP.BATCH],obj=='dense')
        epoch=30
        todo=match['additional_steps']
        torch.cuda.synchronize()
        start=time.monotonic()
        while todo>0:
            gen=torch.Generator().manual_seed(args.actor+1000*epoch)
            order=torch.randperm(len(ids),generator=gen).to(device)
            for batch in ids[order].split(DP.BATCH):
                loss=replay(batch,1.)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                todo-=1
                if not todo:
                    break
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite matched loss')
            epoch+=1
        torch.cuda.synchronize()
        seconds=time.monotonic()-start
        del replay
        values=torch.cat([B.evaluate(model,d,costs,rr,marker[i:i+len(rr)],1.)
                          for i,rr in zip(range(0,len(dev),32),val.split(32))])
        F.atomic_save(model.state_dict(),root/f'compute_{obj}.pt')
        write_json(target,dict(**meta,**match,objective=obj,ids=b1['ids'],family=b1['family'],
                              extra_seconds=seconds,baseline_seconds=b1['seconds'],warm_dp_seconds=b3['seconds'],
                              teacher_cpu_seconds=teacher['seconds'],final=values.tolist()))
        print(obj,match,'final greedy',values[:,-1].mean(0))


if __name__=='__main__':
    main()
