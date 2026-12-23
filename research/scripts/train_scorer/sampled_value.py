"""Sampled actor-critic and finite-horizon fitted value controls for streaming retention."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import resource
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from scripts.train_scorer import unified_retention as base, unified_tuned as tuned


class Survivor(nn.Module):
    """Scores every possible survivor set in parallel without constructing subsets of history."""
    def __init__(self, dim, width=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width))
        self.read = nn.Sequential(nn.Linear(width*2+9, 96), nn.SiLU(), nn.Linear(96, 64),
                                  nn.SiLU(), nn.Linear(64, 1))
        self.register_buffer("freq", torch.tensor([.0625, .25, .5, 1.]))

    def forward(self, features, clock, pool):
        z = self.enc(features)
        b = pool.size(1)-1
        u = torch.cat((z, z.square()), dim=-1)
        kept = (u.sum(dim=1, keepdim=True) - u) / b
        t = clock.float()[:, None]
        phase = t * self.freq
        codes = torch.cat((t.log1p()/4, phase.sin(), phase.cos()), dim=1)
        return self.read(torch.cat((kept, codes[:, None].expand(-1,b+1,-1)), dim=2)).squeeze(-1)


def corrected(logp, critic, drop, returns):
    baseline = (returns.sum(-1, keepdim=True)-returns)/(returns.shape[-1]-1)
    c = critic.detach()
    selected = c.gather(-1,drop[...,None]).squeeze(-1)
    score = logp.gather(-1,drop[...,None]).squeeze(-1)
    correction = (logp.exp()*c).sum(-1)
    return (score*(returns.detach()-baseline-selected) + correction).sum(0).mean()


@torch.no_grad()
def target(cost, scores, logp):
    if logp is None:
        v = scores.amin(-1)
    else:
        v = (logp.exp()*scores).sum(-1)
    y = cost.clone()
    y[:-1] += v[1:]
    return y


def improve(scores, logp, temperature):
    with torch.no_grad():
        objective = .5*(logp-scores/temperature)
        return objective.softmax(dim=-1)


def collect(data, rows, n, policy, critic, mode, generator, k, tau):
    budget = data.budget
    ids = rows.repeat_interleave(k)
    slots = torch.arange(budget)
    kept = slots.expand(len(ids),-1)
    uniforms = torch.rand(n,len(ids),generator=generator)
    memories, logs, qs, actions = [], [], [], []
    for t in range(n):
        clock = torch.full_like(ids,t)
        pool = torch.cat((kept,(clock+budget)[:,None]),1)
        with torch.no_grad():
            x = data.features(ids,clock,pool)
        q = critic(x,clock,pool)
        lp = F.log_softmax(-q.detach()/tau if policy is None else policy(x,clock,pool),-1)
        with torch.no_grad():
            drop = (uniforms[t,:,None] >= lp.exp().cumsum(-1)[:,:-1]).sum(1)
            if mode in ("ac", "fqi"):
                u = uniforms[t].view(-1,k)[:, :k//2]
                drop.view(-1,k)[:, :k//2] = (u*(budget+t+1)).long().clamp(max=budget)
            kept = pool.gather(1,slots + (slots >= drop[:,None]).long())
        memories.append(kept)
        actions.append(drop)
        logs.append(lp)
        qs.append(q)
    weights = data.weights(n)[:,None].expand(-1,len(rows))
    costs, visits, calls = base.sampler._costs(data.cost,rows,weights,memories,k,True)
    dims = (n,len(rows),k)
    return (torch.stack(logs).view(*dims,budget+1),torch.stack(qs).view(*dims,budget+1),
            torch.stack(actions).view(*dims),costs,visits,calls)


def train(data, ids, seed, mode, *, epochs=30, k=16, batch=64):
    if mode == "reinforce":
        policy,logits,meta = tuned.train(data,ids,seed,dict(lr=.001,interaction=True,exploration=0.,name="interact"))
        return policy,logits,meta,None
    actor_seed = base.SEEDS[seed]
    torch.manual_seed(actor_seed)
    sample = data.features(ids[:2],torch.zeros_like(ids[:2]),torch.arange(data.budget+1).expand(2,-1))
    d = sample.size(-1)
    policy = None if mode=="fqi" else Survivor(d)
    torch.manual_seed(actor_seed + 421)
    critic = Survivor(d)
    opt = torch.optim.AdamW(critic.parameters(),lr=.002,weight_decay=.0001)
    if policy is not None:
        actor_opt = torch.optim.AdamW(policy.parameters(),lr=.001,weight_decay=.0001)
    shuffle = torch.Generator().manual_seed(actor_seed+1000)
    roll = torch.Generator().manual_seed(actor_seed+2000)
    counts = dict(steps=0,decisions=0,visits=0,forecasts=0)
    tau = .015
    history = []
    start = perf_counter()
    for epoch in range(1,epochs+1):
        metrics = torch.zeros(3)
        seen = 0
        for n,rows0 in base.batches(data,ids,shuffle):
            for rows in rows0.split(batch):
                lp,q,a,cost,visits,calls = collect(data,rows,n,policy,critic,mode,roll,k,tau)
                returns = cost.flip(0).cumsum(0).flip(0)
                pred = q.gather(-1,a[...,None]).squeeze(-1)
                if mode=="corrected":
                    y = returns
                    actor_loss = corrected(lp,q,a,returns)
                else:
                    y = target(cost,q,lp if mode=="ac" else None)
                    actor_loss = -(improve(q,lp,tau)*lp).sum(-1).mean() if policy is not None else None
                value_loss = F.mse_loss(pred,y)
                if actor_loss is not None:
                    actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
                    actor_opt.step()
                opt.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                counts["steps"] += 1
                counts["decisions"] += n*len(rows)*k
                counts["visits"] += visits
                counts["forecasts"] += calls
                seen += len(rows)
                metrics += len(rows)*torch.stack((returns[0].mean(),returns[0,:,-(k//2):].mean(),
                                                 value_loss.detach()))
        assert seen==len(ids)
        total,actor_cost,mse = (metrics/seen).tolist()
        history.append(dict(epoch=epoch,behavior_cost=total,actor_cost=actor_cost,critic_mse=mse,
                            seconds=perf_counter()-start))
        if epoch in (1,5,10,20,epochs):
            print(mode,seed,history[-1],flush=True)
    model = critic if policy is None else policy
    model.eval()
    critic.eval()

    def logits(rows,clock,pool):
        scores = model(data.features(rows,clock,pool),clock,pool)
        return -scores/tau if mode=="fqi" else scores

    pars = sum(p.numel() for p in model.parameters())
    training = pars+(sum(p.numel() for p in critic.parameters()) if policy is not None else 0)
    meta = dict(**counts,history=history,seed=seed,actor_seed=actor_seed,seconds=perf_counter()-start,
                parameters=pars,training_parameters=training,feature_dim=d,
                config=dict(name=mode,tau=tau,critic_lr=.002,actor_lr=.001),epochs=epochs,
                paths=k,budget=data.budget,batch_size=batch,ntrain=len(ids),device="cpu")
    return model,logits,meta,critic


def run(stage,cell,name,seed,root):
    env,variant = cell.split("/")
    adapter = import_module("scripts.train_scorer.unified_"+env)
    out = root/("fits" if stage=="fit" else "dev")/name/str(seed)
    if (out/"scores.json").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    data = adapter.load(variant,seed,torch.device("cpu"))
    assert not torch.isin(data.groups[data.train_ids],data.groups[data.eval_ids]).any()
    fit,dev = tuned.dev_split(data) if stage=="dev" else (data.train_ids,None)
    sources = {Path(p).name:base.digest(p) for p in
               (__file__,adapter.__file__,base.__file__,tuned.__file__,base.sampler.__file__)}
    print("START",cell,name,seed,stage,sources,flush=True)
    model,logits,meta,critic = train(data,fit,seed,name)
    meta.update(env=env,variant=variant,name=name,job=os.getenv("SLURM_JOB_ID"),sources=sources,
                peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                train_units=data.groups[fit].unique().tolist(),torch=torch.__version__)
    if critic is not None and model is not critic:
        torch.save(critic.state_dict(),out/"critic.pt")
        meta["critic"] = base.digest(out/"critic.pt")
    if stage=="dev":
        units,losses = tuned.held_loss(data,dev,logits)
        meta.update(units=units,losses=losses,loss=sum(losses)/len(losses))
        tuned.save(out/"scores.json",meta)
        print("DEV",meta["loss"])
    else:
        tuned.evaluate(data,out,model,logits,meta)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=("dev","fit"))
    ap.add_argument("cell")
    ap.add_argument("name",choices=("ac","fqi","corrected","reinforce"))
    ap.add_argument("seed",type=int,choices=base.SEEDS)
    ap.add_argument("root",type=Path)
    run(**vars(ap.parse_args()))
