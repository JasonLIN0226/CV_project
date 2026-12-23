"""Streaming actor with projected KL updates and backward critics on sampled paths."""
import argparse
from importlib import import_module
import json
import math
import os
from pathlib import Path
import resource
from time import perf_counter

import torch
from torch import nn

from scripts.train_scorer import unified_retention as base, unified_tuned as tuned


CONFIGS = [dict(ridge=r, extra=m, temp=.01, passes=3) for m in (0,12) for r in (.1,10.)]
ROOT = Path("runs/sampled_value_20261221/backward")


def features(x, projection, nonlinear):
    u = torch.tanh(x.double() @ projection)
    if nonlinear.size(1):
        u = torch.cat((u, (.7*(u @ nonlinear)).cos()),-1)
    return torch.cat((torch.ones_like(u[...,:1]),u),-1)


def cross(z):
    if z.size(-2)==1:
        return z[...,0,:,None]*z[...,0,None,:]
    left = z.cumsum(-2)[...,:-1,:]
    return (left.transpose(-1,-2) @ z[...,1:,:]) / math.comb(z.size(-2),2)


def energies(z, matrix):
    u = z @ matrix
    before = u.cumsum(1)-u
    after = z.sum(1,keepdim=True)-z.cumsum(1)
    if z.size(1)==2:
        return (u*z).sum(-1).flip(1)
    total = (before*z).sum((-1,-2))[:,None]
    return (total-(before*z+u*after).sum(-1))/math.comb(z.size(1)-1,2)


class Policy(nn.Module):
    def __init__(self,dim,length,extra,seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        projection = torch.eye(dim,dtype=torch.float64) if dim<=24 else torch.randn(
            dim,24,generator=g,dtype=torch.float64)/math.sqrt(dim)
        self.register_buffer("projection",projection)
        self.register_buffer("nonlinear",torch.randn(projection.size(1),extra,generator=g,dtype=torch.float64))
        self.register_buffer("freq",torch.arange(min(8,length),dtype=torch.float64)*math.pi/length)
        d = projection.size(1)+extra+1
        self.register_buffer("weights",torch.zeros(len(self.freq),d,d,dtype=torch.float64))

    def basis(self,t):
        return ((t.double()[...,None]+.5)*self.freq).cos()

    def embed(self,x):
        return features(x,self.projection,self.nonlinear)

    def forward(self,x,clock,pool):
        z = self.embed(x)
        if torch.all(clock==clock[0]):
            return energies(z,torch.einsum("i,ijk->jk",self.basis(clock[0]),self.weights))
        return energies(z,torch.einsum("bi,ijk->bjk",self.basis(clock),self.weights))


def roll(data,ids,n,actor,k,pass_id,generator):
    r = ids.repeat_interleave(k)
    b = data.budget
    slots = torch.arange(b)
    m = slots.expand(len(r),-1)
    mem, actions = [m], []
    take = k if pass_id==0 else k//2
    for t in range(n):
        clock = torch.full_like(r,t)
        pool = torch.cat((m,(clock+b)[:,None]),1)
        u = torch.rand(len(r),generator=generator,dtype=torch.float64)
        a = (u*(t+b+1)).long().clamp(max=b)
        if take<k:
            mask = torch.arange(len(r))%k>=take
            rr,ct,p = r[mask],clock[mask],pool[mask]
            scores = actor(data.features(rr,ct,p),ct,p)
            a[mask] = (u[mask,None]>=scores.softmax(1).cumsum(1)[:,:-1]).sum(1)
        m = pool.gather(1,slots+(slots>=a[:,None]).long())
        mem.append(m)
        actions.append(a)
    costs,visits,forecasts = base.sampler._costs(data.cost,ids,data.weights(n)[:,None].expand(-1,len(ids)),
                                                mem[1:],k,True)
    return dict(rows=r,mem=mem,drops=actions,cost=costs.view(n,-1).double(),visits=visits,calls=forecasts)


def ridge(phi,y,lam):
    x = phi.flatten(1)
    gram = x.T @ x
    gram.diagonal().add_(lam)
    return torch.linalg.solve(gram,x.T @ y).reshape(phi.shape[1:])


@torch.no_grad()
def fit(data,ids,seed,config):
    start = perf_counter()
    b = data.budget
    k = 16
    actor_seed = base.SEEDS[seed]
    generator = torch.Generator().manual_seed(actor_seed+2000)
    d = data.features(ids[:2],torch.zeros_like(ids[:2]),torch.arange(b+1).expand(2,-1)).size(-1)
    lengths = data.steps[ids]
    nmax = int(lengths.max())
    actor = Policy(d,nmax,config["extra"],actor_seed)
    basis = actor.basis(torch.arange(nmax))
    forecast_count,visits,decisions = 0,0,0
    for p in range(config["passes"]):
        paths = {}
        for n in lengths.unique().tolist():
            paths[n] = roll(data,ids[lengths==n],n,actor,k,p,generator)
            forecast_count += paths[n]["calls"]
            visits += paths[n]["visits"]
            decisions += n*len(paths[n]["rows"])
        new = torch.zeros(nmax,*actor.weights.shape[1:],dtype=torch.float64)
        for t in reversed(range(nmax)):
            samples,ys,allsets = [],[],[]
            for n,path in paths.items():
                if n<=t:
                    continue
                r = path["rows"]
                ct = torch.full_like(r,t)
                pool = torch.cat((path["mem"][t],(ct+b)[:,None]),1)
                z = actor.embed(data.features(r,ct,pool))
                slots = torch.arange(b)
                a = path["drops"][t][:,None]
                remain = z[torch.arange(len(r))[:,None],slots+(slots>=a).long()]
                samples.append(cross(remain))
                y = path["cost"][t]
                if t+1<n:
                    y = y + path["future"]
                ys.append(y)
                allsets.append((path,z))
            value = ridge(torch.cat(samples),torch.cat(ys),config["ridge"])
            old = torch.einsum("i,ijk->jk",basis[t],actor.weights)
            new[t] = .5*(old-value/config["temp"])
            for path,z in allsets:
                q = energies(z,value)
                path["future"] = (energies(z,new[t]).softmax(1)*q).sum(1)
        w = torch.linalg.lstsq(basis,new.flatten(1)).solution
        actor.weights.copy_(w.view_as(actor.weights))
        assert torch.isfinite(actor.weights).all()
        print("pass",p+1,seed,config,perf_counter()-start,flush=True)

    def logits(rows,clock,pool):
        return actor(data.features(rows,clock,pool),clock,pool)

    meta = dict(name="backward",seed=seed,actor_seed=actor_seed,seconds=perf_counter()-start,
                config=config,steps=nmax*config["passes"],decisions=decisions,visits=visits,
                forecasts=forecast_count,parameters=sum(x.numel() for x in actor.buffers()),
                peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                job=os.getenv("SLURM_JOB_ID"),budget=b,feature_dim=d,train_units=data.groups[ids].unique().tolist())
    return actor,logits,meta


def verify():
    g = torch.Generator().manual_seed(3)
    for b in (1,2,6):
        z = torch.randn(9,b+1,5,generator=g,dtype=torch.float64)
        m = torch.randn(5,5,generator=g,dtype=torch.float64)
        q = energies(z,m)
        for a in range(b+1):
            ref = (cross(z[:,torch.arange(b+1)!=a])*m).sum((-1,-2))
            torch.testing.assert_close(q[:,a],ref)
    print("checked scores against explicit deletions")


def run(stage,idx):
    verify()
    code = base.digest(__file__)
    protocol = base.digest(ROOT/"protocol.md")
    if stage=="select":
        losses = []
        for i in range(len(CONFIGS)):
            vals = []
            for s in tuned.DEV_SEEDS:
                row = json.loads((ROOT/"dev"/str(i)/str(s)/"scores.json").read_text())
                assert (row["protocol"],row["code"],row["config"],row["seed"])==(protocol,code,CONFIGS[i],s)
                vals.append(row["loss"])
            losses.append(sum(vals)/len(vals))
        best = min(range(len(CONFIGS)),key=losses.__getitem__)
        tuned.save(ROOT/"selection.json",dict(index=best,losses=losses,config=CONFIGS[best],
                                               code=code,protocol=protocol))
        print(best,losses)
        return
    data = import_module("scripts.train_scorer.unified_fetch").load("pickup",17,torch.device("cpu"))
    if stage=="dev":
        seed = tuned.DEV_SEEDS[idx%2]
        config = CONFIGS[idx//2]
        train,dev = tuned.dev_split(data)
        out = ROOT/"dev"/str(idx//2)/str(seed)
    else:
        seed = list(base.SEEDS)[idx]
        lock = json.loads((ROOT/"selection.json").read_text())
        assert lock["code"]==code and lock["protocol"]==protocol
        config = CONFIGS[lock["index"]]
        train = data.train_ids
        out = ROOT/"fits"/"backward"/str(seed)
    actor,logits,meta = fit(data,train,seed,config)
    meta.update(protocol=protocol,code=code,variant="pickup",env="fetch")
    if stage=="dev":
        units,losses = tuned.held_loss(data,dev,logits)
        meta.update(loss=sum(losses)/len(losses),units=units,losses=losses)
        tuned.save(out/"scores.json",meta)
        print("DEV",seed,meta["loss"])
    else:
        tuned.evaluate(data,out,actor,logits,meta)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["dev","select","fit"])
    args = parser.parse_args()
    run(args.stage,int(os.getenv("SLURM_ARRAY_TASK_ID","0")))
