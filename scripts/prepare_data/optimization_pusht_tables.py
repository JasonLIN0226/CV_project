"""Build delay-specific costs from edited images, including every changed early target."""
import json
import math
import time
import torch
import numpy as np

from scripts.train_scorer import pusht_feedback as F
from scripts.train_scorer.optimization_pusht_warm import parse,write_json,load
P=F.P
DELAYS=(5,10,20,30)


def replace_frames(z,rows,old,now,clean,marked):
    z=z.clone()
    z[rows[:,None],old]=clean
    z[rows[:,None],now]=marked
    return z


def project(z,q,bases):
    x=(z-bases['mean'])/bases['std']
    n=int(q.max())+1
    current=x[:,:n]
    diff=torch.stack([x[:,h:h+n]-current-bases['target_mean'][k]
                      for k,h in enumerate(P.HORIZONS)],2)
    return dict(p=(current-bases['proj_mean'])@bases['proj'],y=diff@bases['out_basis'],
                squared=diff.square().sum(-1))


@torch.no_grad()
def build(reader,d,dim):
    q=d['q']
    tables={}
    calls=0
    for t in range(F.FIRST,int(q.max())+1):
        n=t-P.R+1
        i,j=F.pairs(n,q.device)
        valid=torch.where(q>=t)[0]
        target=torch.zeros((len(q),len(i)),device=q.device)
        for rows in valid.split(max(1,min(512,12288//len(i)))):
            clocks=torch.full_like(rows,t)
            indices=torch.arange(n,device=q.device).expand(len(rows),-1)
            present,slots,future=F.reader_input(d,rows,clocks,indices)
            h=reader.slot(slots)
            left,right=h[:,i],h[:,j]
            a=reader.present(present)[:,None].expand(-1,len(i),-1)
            b=reader.future(future)[:,None].expand(-1,len(i),-1)
            features=torch.cat((a,(left+right)*.5,torch.maximum(left,right),b,a.new_ones((*a.shape[:2],1))),-1)
            coeff=reader.trunk(features).view(-1,len(P.HORIZONS),P.RANK)
            ix=rows.repeat_interleave(len(i))
            loss=F.mse(d,ix,torch.full_like(ix,t),coeff,dim)
            target[rows]=loss.mean(-1).view(len(rows),len(i))
        calls+=len(valid)*len(i)
        tables[t]=target.cpu()
    return tables,calls


@torch.no_grad()
def validate(reader,d,tables,z,bases,original):
    dev=d['q'].device
    eps=torch.arange(min(12,len(z)),device=dev)
    x=(z[eps]-bases['mean'])/bases['std']
    q=d['q'][eps]
    maximum=terminal=0.
    for t in range(F.FIRST,int(q.max())+1):
        rows=eps[q>=t]
        if not len(rows):
            continue
        a=t-P.R
        pairs=torch.stack((rows%(a-1),torch.full_like(rows,a)),1)
        c=torch.full_like(rows,t)
        pr,sl,fu=F.reader_input(d,rows,c,pairs)
        coeff=reader(pr,sl,torch.ones_like(pairs,dtype=pr.dtype),fu)
        decoded=x[rows,t,None]+bases['target_mean']+coeff@bases['out_basis'].T
        target=x[rows][:,[t+h for h in P.HORIZONS]]
        actual=(decoded-target).square().mean((1,2))
        reference=tables[t][rows.cpu(),F.pair_id(*pairs.T).cpu()].to(dev)
        maximum=max(maximum,(actual-reference).abs().max().item())
        if (q==t).any():
            match=eps[q==t]
            keep=torch.stack((torch.full_like(match,a-1),torch.full_like(match,a)),1)
            pr,sl,fu=F.reader_input(original,match,torch.full_like(match,t),keep)
            val=reader(pr,sl,torch.ones_like(keep,dtype=pr.dtype),fu)
            orig=F.mse(original,match,torch.full_like(match,t),val,x.shape[-1]).mean(-1)
            other=tables[t][match.cpu(),F.pair_id(a-1,a)].to(dev)
            terminal=max(terminal,(orig-other).abs().max().item())
    if max(maximum,terminal)>5e-5:
        raise ValueError(f'Changed table does not match direct decoder {maximum}, {terminal}')
    return maximum,terminal


@torch.no_grad()
def main():
    args=parse().parse_args()
    root,out,_,data,d,tr,va,meta=load(args)
    base=root.parent.parent
    dest=root.parent/'delay'
    dest.mkdir(exist_ok=True)
    _,_,_,reader,bases,archive=F.get_data(args)
    device=d['q'].device
    if device.type!='cuda':
        raise ValueError('CUDA needed')
    b={k:torch.as_tensor(v,device=device) for k,v in bases.items()}
    encoding=json.loads((args.out/args.version/'delay_encoding.json').read_text())
    assert encoding['variant']==args.version
    for split,idx,delays in [('validation',va,('long',)),('train',tr,DELAYS)]:
        start=time.monotonic()
        with np.load(base/f'delay_features_{split}.npz',allow_pickle=False) as edits:
            assert np.array_equal(data['id'][idx],edits['id'])
            assert np.array_equal(data['q'][idx],edits['clocks'][:,1])
            positions=torch.tensor(edits['index'],device=device,dtype=torch.long)
            embeddings=torch.tensor(edits['z'],device=device)
        rows=torch.arange(len(idx),device=device)
        q=d['q'][idx]
        total=int(q.max())+1+max(P.HORIZONS)
        z=torch.zeros(len(idx),total,int(data['dim']),device=device)
        for lo in range(0,len(idx),96):
            local=idx[lo:lo+96]
            chunk=np.zeros((len(local),total,int(data['dim'])),np.float32)
            for j,k in enumerate(local):
                arr=np.load(archive/'features'/f"{data['id'][k]}.npy")
                chunk[j,:min(len(arr),total)]=arr[:total]
            z[lo:lo+len(local)]=torch.from_numpy(chunk)
        original={k:(v if k=='gram' else v[idx]) for k,v in d.items()}
        check=project(z[:12],q[:12],b)
        for k,ref in check.items():
            for row,last in enumerate(q[:12].tolist()):
                torch.testing.assert_close(ref[row,:last+1],original[k][row,:last+1],atol=.01,rtol=1e-4)
        for j,delay in enumerate(delays,1):
            receipt=out.parent/f'delay_{delay}.json'
            target=dest/f'{delay}.pt'
            if receipt.exists() and target.exists():
                old=json.loads(receipt.read_text())
                assert old['reader_sha256']==meta['reader_sha256'] and old['encoder_job']==encoding['job']
                continue
            stamp=time.monotonic()
            altered=replace_frames(z,rows,positions[:,0],positions[:,j],embeddings[:,0],embeddings[:,j])
            assert torch.equal(z[rows[:,None],q[:,None]+torch.arange(-3,13,device=device)],
                               altered[rows[:,None],q[:,None]+torch.arange(-3,13,device=device)])
            v=dict(actions=original['actions'],gram=d['gram'],q=q)
            v.update(project(altered,q,b))
            costs,calls=build(reader,v,int(data['dim']))
            expected=sum(math.comb(t-P.R+1,2)*int((q>=t).sum()) for t in costs)
            assert calls==expected and all(torch.isfinite(u).all() for u in costs.values())
            direct,fifo=validate(reader,v,costs,altered,b,original)
            F.atomic_save(dict(p=v['p'].cpu(),costs=costs,ids=data['id'][idx].tolist(),
                               reader=meta['reader_sha256'],delay=delay),target)
            info=dict(variant=args.version,reader=args.seed,reader_sha256=meta['reader_sha256'],
                      job=meta['job'],encoder_job=encoding['job'],delay=delay,split=split,
                      calls=calls,clock_count=len(costs),gpu=torch.cuda.get_device_name(),
                      seconds=time.monotonic()-stamp,cumulative=time.monotonic()-start,
                      direct_error=direct,fifo_invariance_error=fifo)
            write_json(receipt,info)
            print(info,flush=True)
            del altered,v,costs
        del z,embeddings,positions


if __name__=='__main__':
    main()
