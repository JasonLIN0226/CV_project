"""Fit distinct objectives to identical sampled decision records and branch costs."""
import json
import time

import numpy as np
import torch

from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_warm import digest, load, parse, write_json

F,DP=B.F,B.DP
CONTINUATIONS=('fixed','reservoir','current','hindsight')
OBJECTIVES=('soft','regression','risk')


@torch.no_grad()
def records(model,d,rows,tables,mixed,generator):
    path,_=F.trace(d,rows,model,generator)
    query=d['q'][rows]
    vals=[]
    indices=[]
    suffix=0.
    for t in range(int(query.max()),F.FIRST-1,-1):
        a=t-F.P.R
        logits,branch=B.scores(model,d,rows,t)
        p=logits.softmax(-1)
        immediate=tables[t][rows]*B.weights(query,t,mixed)[:,None]
        post=immediate[...,None]+suffix
        if isinstance(suffix,float):
            post=post.expand(-1,-1,4)
        q=post[:,branch]
        suffix=torch.stack((q[:,:,2,0],(q[:,:,0,1]+q[:,:,1,1]+(a-1)*q[:,:,2,1])/(a+1),
                            (q[:,:,:,2]*p).sum(-1),q[:,:,:,3].amin(-1)),-1)
        ix=torch.where(query>=t)[0]
        pool=path[ix,t-F.FIRST]
        idx=F.pair_id(pool[:,0],pool[:,1])
        vals.append(q[ix,idx])
        indices.append(torch.cat((rows[ix,None],torch.full_like(ix[:,None],t),pool),-1))
    return torch.cat(indices),torch.cat(vals),suffix[:,0,2]


def fit(x,cost,loss_type,seed):
    torch.manual_seed(seed)
    model=F.R.Scorer().to(x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=DP.LR,weight_decay=DP.DECAY)
    centered=cost-cost.mean(1,keepdim=True)
    scale=centered.square().mean().sqrt()
    if not scale.isfinite() or not scale.item()>0:
        raise ValueError('No usable relative costs')
    value=centered/scale
    labels=(-value).softmax(-1)
    gen=torch.Generator().manual_seed(seed)
    for _ in range(30):
        for batch in torch.randperm(len(cost),generator=gen).to(x.device).split(1024):
            logits=model(x[batch])
            if loss_type=='regression':
                loss=(logits-logits.mean(-1,keepdim=True)+value[batch]).square().mean()
            elif loss_type=='risk':
                loss=(logits.softmax(-1)*value[batch]).sum(-1).mean()
            elif loss_type=='soft':
                loss=-(logits.log_softmax(-1)*labels[batch]).sum(-1).mean()
            else:
                raise ValueError(loss_type)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval(),scale.item()


def main():
    parser=parse()
    parser.add_argument('--objective',required=True,choices=['terminal','dense'])
    parser.add_argument('--continuations',nargs='+',default=CONTINUATIONS,choices=CONTINUATIONS)
    args=parser.parse_args()
    root,out,directory,data,d,train,dev,meta=load(args)
    obj=args.objective
    mixed=obj=='dense'
    path=root/f'warm_{obj}.pt'
    teacher=json.loads((out/f'warm_{obj}.json').read_text())
    assert digest(path)==teacher['sha256'] and meta['reader_sha256']==teacher['reader_sha256']
    device=d['q'].device
    model=F.R.Scorer().to(device).eval()
    model.load_state_dict(torch.load(path,weights_only=True,map_location=device))
    tables=DP.tables(directory,data,device)
    rows=torch.as_tensor(train,device=device)
    state_file=root/f'fixed_panel_{obj}.pt'
    if state_file.exists():
        state=torch.load(state_file,weights_only=True,map_location=device)
        assert state['teacher']==teacher['sha256']
        s,q=state['s'],state['q']
    else:
        start=time.monotonic()
        gen=torch.Generator(device=device).manual_seed(22931+args.actor)
        pairs=[]
        for i,batch in enumerate(rows.split(32)):
            s,q,current=records(model,d,batch,tables,mixed,gen)
            if i==0:
                with torch.inference_mode():
                    ref=DP.risk(model,d,tables,batch,mixed)
                    torch.testing.assert_close(ref,current,rtol=2e-5,atol=1e-6)
            pairs.append((s,q))
        s,q=[torch.cat(x) for x in zip(*pairs)]
        if len(s)!=int((d['q'][rows]-F.FIRST+1).sum()) or not torch.isfinite(q).all():
            raise ValueError('Incomplete panel')
        if (q[:,:,3,None]-q[:,:,:3]).amax()>1e-4:
            raise ValueError('Hindsight exceeds a feasible continuation')
        F.atomic_save(dict(s=s,q=q,teacher=teacher['sha256'],seconds=time.monotonic()-start),state_file)
    x=torch.cat([F.features(d,t[:,0],t[:,1],t[:,2:]) for t in s.split(2048)])
    print('rows',len(x),'panel',digest(state_file))
    val=torch.as_tensor(dev,device=device)
    marker=torch.as_tensor(data['marker'][dev],device=device)
    for cont in args.continuations:
        for objective in OBJECTIVES:
            key=f'objective_{obj}_{cont}_{objective}'
            if (out/(key+'.json')).exists():
                continue
            start=time.monotonic()
            student,scale=fit(x,q[:,:,CONTINUATIONS.index(cont)],objective,args.actor)
            fit_seconds=time.monotonic()-start
            values=torch.cat([B.evaluate(student,d,tables,batch,marker[i:i+len(batch)],1.)
                              for i,batch in zip(range(0,len(dev),16),val.split(16))])
            F.atomic_save(student.cpu().state_dict(),root/(key+'.pt'))
            write_json(out/(key+'.json'),dict(**meta,feedback=obj,continuation=cont,objective=objective,
                       teacher=teacher['sha256'],panel=digest(state_file),normalizer=scale,fit_seconds=fit_seconds,
                       states=len(x),updates=30*((len(x)+1023)//1024),ids=data['id'][dev].tolist(),
                       families=data['family'][dev].tolist(),values=values[:,[0,4]].tolist()))
            print(key,values.mean(0)[[0,4]].tolist(),'fit seconds',fit_seconds,flush=True)


if __name__=='__main__':
    main()
