"""Diagnostic only. Intervene after the final marked observation enters the candidates."""
import time

import numpy as np
import torch

from scripts.evaluate.optimization_pusht_nodes import transitions
from scripts.train_scorer import optimization_pusht as B
from scripts.train_scorer.optimization_pusht_warm import load, parse, write_json

F, DP = B.F, B.DP
LAMBDAS = (0.,.25,.5,.75,1.)
HORIZONS = (5,10,20,None)


@torch.inference_mode()
def singles(reader, data, d, rows):
    result = {}
    for t in range(F.P.R+1, int(d['q'][rows].max())+1):
        width = t-F.P.R+1
        rr = rows.repeat_interleave(width)
        index = torch.arange(width,device=rows.device).repeat(len(rows))[:,None]
        clocks = torch.full_like(rr,t)
        present,slots,actions = F.reader_input(d,rr,clocks,index)
        forecast = reader(present,slots,torch.ones_like(index,dtype=slots.dtype),actions)
        price = F.mse(d,rr,clocks,forecast,int(data['dim'])).mean(-1)
        result[t] = price.view(len(rows),width)
    return result


def paths(model, d, rows, t, budget):
    device=rows.device
    a=t-F.P.R
    if budget==2:
        logits,branch=B.scores(model,d,rows,t)
        i,j=F.pairs(a+1,device)
        after=torch.stack((i,j),-1)
    elif budget==1:
        ix=torch.arange(a,device=device)
        after=torch.arange(a+1,device=device)[:,None]
        branch=torch.stack((torch.full_like(ix,a),ix),-1)
        x=F.features(d,rows,torch.full_like(rows,t),after[:,0].expand(len(rows),-1))
        pool=torch.stack((ix,torch.full_like(ix,a)),-1)
        logits=model(x[:,pool])
    else:
        raise ValueError('Expected one or two slots')
    return logits,branch,after


@torch.inference_mode()
def intervene(model,d,tables,rows,last,budget,tau):
    device=rows.device
    n=len(rows)
    first=F.P.R+budget
    arrival=last+F.P.R
    query=d['q'][rows]
    targets=torch.stack([query if h is None else torch.minimum(query,arrival+h) for h in HORIZONS],1)
    if (arrival < first).any() or (arrival>=query).any():
        raise ValueError('Invalid intervention clock')
    lambdas=torch.tensor(LAMBDAS,device=device)[None,None,None,:,None,None]
    mass=torch.ones((n,1),device=device)
    natural={}
    for t in range(first,int(arrival.max())+1):
        logits,branch,after=paths(model,d,rows,t,budget)
        natural[t]=mass
        mass=transitions(logits.div(tau).softmax(-1),branch,mass,len(after))
    values=torch.zeros((n,2,2,len(LAMBDAS),len(HORIZONS),3),device=device)
    future=0.
    for t in range(int(query.max()),int(arrival.min())-1,-1):
        logits,branch,after=paths(model,d,rows,t,budget)
        kept=(after[None,:,:]==last[:,None,None]).any(-1)
        standard=(logits/tau).softmax(-1)
        possible=kept[:,branch]
        forbidden=possible.any(-1,keepdim=True)&~possible
        protected=(logits/tau).masked_fill(forbidden,-torch.inf).softmax(-1)
        probs=standard[...,None,None,None]+lambdas*(protected-standard)[...,None,None,None]
        price=tables[t]
        terminal=(targets==t)[:,None,:]
        early=((targets>t)/(targets-first).clamp_min(1))[:,None,:]
        immediate=torch.stack((price[:,:,None]*terminal,price[:,:,None]*early,kept[:,:,None]*terminal),-1)
        post=immediate[:,:,None]+future
        if isinstance(future,float):
            post=post.expand(-1,-1,len(LAMBDAS),-1,-1)
        children=post[:,branch]
        if t in natural:
            keep=children[:,:,:-1].mean(2)
            drop=children[:,:,-1]
            pair=torch.stack((keep,drop),2)
            at=(arrival==t)
            weighted=(pair*natural[t][:,:,None,None,None,None]).sum(1)
            values[at]=torch.stack((pair[:,0],weighted),1)[at]
        future=(probs*children).sum(2)
    if not torch.isfinite(values).all():
        raise ArithmeticError('Nonfinite intervention')
    torch.testing.assert_close(values[:,:,0,-1,:,2],torch.ones_like(values[:,:,0,-1,:,2]),atol=2e-5,rtol=1e-5)
    torch.testing.assert_close(values[:,:,1],values[:,:,1,:1].expand_as(values[:,:,1]),atol=2e-5,rtol=1e-5)
    return values,targets-arrival[:,None]


def run(args):
    root,out,directory,data,d,ids,dev,meta=load(args)
    device=d['q'].device
    if args.source=='legacy' and args.actor!=args.seed:
        raise ValueError('Legacy fits use diagonal seed pairs')
    all_costs=DP.tables(directory,data,device)
    if args.development:
        ix=dev
        label='development'
        assert not set(data['family'][dev]).intersection(data['family'][ids])
    else:
        ix=ids[np.isin(data['family'][ids],np.unique(data['family'][ids])[:args.families])]
        label=str(args.families)
    rows=torch.as_tensor(ix,device=device)
    reader=F.get_data(args)[3]
    model=F.R.Scorer().to(device).eval()
    for budget in (2,1):
        cached=[]
        for rr in rows.split(24):
            cost={t:v[rr] for t,v in all_costs.items()} if budget==2 else singles(reader,data,d,rr)
            cached.append(cost)
        for obj in args.objectives:
            target=out/f'intervention_{args.source}_{obj}_k{budget}_{label}.json'
            if target.exists():
                continue
            path=(directory/'exact_all_clocks'/f'dp_{obj}.pt' if args.source=='legacy' else
                  root/f'{args.source}_{obj}'/'epoch_30.pt')
            model.load_state_dict(torch.load(path,weights_only=True,map_location=device))
            tau=B.temperature(args.source,29)
            start=time.monotonic()
            results=[]
            delays=[]
            for rr,tabs in zip(rows.split(24),cached):
                marker=torch.as_tensor(data['marker'][rr.cpu().numpy()],device=device)
                last=(marker*torch.arange(marker.shape[1],device=device)).amax(1)
                vals,gaps=intervene(model,d,tabs,rr,last,budget,tau)
                results.append(vals.cpu())
                delays.append(gaps.cpu())
            v=torch.cat(results)
            effect=torch.stack((v[:,:,1,...,0]-v[:,:,0,...,0],v[:,:,0,...,1]-v[:,:,1,...,1],
                                v[:,:,0,...,2]),-1)
            data_out=dict(**meta,ids=data['id'][ix].tolist(),family=data['family'][ix].tolist(),
                          source=args.source,objective=obj,budget=budget,tau=tau,lambdas=LAMBDAS,
                          delay=torch.cat(delays).tolist(),horizons=HORIZONS,pools=['standard','natural'],
                          columns=['final_gain','early_penalty','survival'],effects=effect.tolist(),
                          seconds=time.monotonic()-start)
            write_json(target,data_out)
            print(args.source,obj,budget,'full horizon',effect.mean(0)[:,:,-1].tolist(),flush=True)


if __name__=='__main__':
    parser=parse()
    parser.add_argument('--source',choices=['legacy','B1','B2','B3','B4'],default='legacy')
    parser.add_argument('--families',type=int,default=24)
    parser.add_argument('--development',action='store_true')
    parser.add_argument('--objectives',nargs='+',default=['terminal','dense'])
    run(parser.parse_args())
