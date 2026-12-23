"""One actor, sampled objective and evaluation rule for all retention environments."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from bounded_memory.methods import sampled_risk as sampler

SEEDS = {17:113, 29:127, 43:149}
WIDTH, K, EPOCHS, BATCH = 128, 16, 30, 64
RECORD = Path('runs/unified_retention_20261220')


class Actor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(dim+2,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH),nn.SiLU())
        self.score = nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,1))

    def forward(self, features, clock, pool):
        age = (pool[:,-1:] - pool).float().log1p()/4
        time = clock[:,None].float().log1p().expand_as(age)/4
        x = torch.cat((features,age.unsqueeze(-1),time.unsqueeze(-1)),dim=-1)
        z = self.embed(x)
        return self.score(torch.cat((z,z.mean(1,keepdim=True).expand_as(z)),dim=-1)).squeeze(-1)


def batches(data, ids, generator=None):
    lengths = data.steps[ids]
    plan = []
    for n in lengths.unique().tolist():
        group = ids[lengths==n]
        if generator is not None:
            order = torch.randperm(len(group), generator=generator).to(ids.device)
            group = group[order]
        plan.extend((n,chunk) for chunk in group.split(BATCH))
    if generator is not None:
        order = torch.randperm(len(plan),generator=generator).tolist()
        plan = [plan[i] for i in order]
    return plan


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(data, logits, generator):
    output = []
    for n, rows in batches(data,data.eval_ids):
        w = data.weights(n)
        sample = sampler.sampled_risk(logits,data.cost,rows,w,budget=data.budget,paths=K,generator=generator)
        risk = torch.zeros(len(rows), device=rows.device)
        active = set(w.nonzero().flatten().tolist())
        for i, (m, _) in enumerate(sampler._walk(logits,rows,data.budget,n,None)):
            if i in active:
                clock = torch.full_like(rows,i)
                last = data.cost(rows,clock,m)
                risk += w[i]*last
        final_clock = torch.full_like(rows,n-1)
        extra = data.metrics(rows,final_clock,m) if hasattr(data,'metrics') else {}
        result = dict(row=rows,group=data.groups[rows],steps=data.steps[rows],kept=m,
                      risk=risk,final_loss=last,stochastic_risk=sample.loss)
        if result.keys() & extra.keys():
            raise ValueError('Duplicate metric')
        result.update(extra)
        output.append({k:v.detach().cpu().numpy() for k,v in result.items()})
    raw = {k:np.concatenate([part[k] for part in output]) for k in output[0]}
    order = np.argsort(raw['row'])
    assert np.array_equal(raw['row'][order],np.sort(data.eval_ids.cpu().numpy()))
    assert all(np.isfinite(v).all() for v in raw.values())
    return {k:v[order] for k,v in raw.items()}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main(a):
    device = torch.device(a.device)
    env = import_module('scripts.train_scorer.unified_'+a.env)
    actor_seed = SEEDS[a.seed]
    data = env.load(a.variant,a.seed,device)
    assert data.budget==2 and not torch.isin(data.train_ids,data.eval_ids).any()
    torch.manual_seed(actor_seed)
    rows = data.train_ids[:2]
    example = data.features(rows,torch.zeros_like(rows),torch.arange(3,device=device).expand(len(rows),-1))
    assert example.shape[:2]==(len(rows),3) and torch.isfinite(example).all()
    actor = Actor(example.size(-1)).to(device)
    optimizer = torch.optim.AdamW(actor.parameters(),lr=.001,weight_decay=.0001)
    out = RECORD/('smoke' if a.smoke else 'fits')/a.env/a.variant/str(a.seed)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'scores.json').exists() and not a.smoke:
        raise FileExistsError(out)
    meta = dict(env=a.env,variant=a.variant,seed=a.seed,actor_seed=actor_seed,smoke=a.smoke,
                device=str(device),machine=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',
                torch=torch.__version__,feature_dim=example.size(-1),ntrain=len(data.train_ids),neval=len(data.eval_ids),
                parameters=sum(t.numel() for t in actor.parameters()),job=os.getenv('SLURM_JOB_ID'),
                width=WIDTH,paths=K,batch_size=BATCH,budget=data.budget,
                sources={Path(p).name:digest(p) for p in (__file__,env.__file__,sampler.__file__,RECORD/'protocol.md')})
    print('START',json.dumps(meta),flush=True)
    def logits(ids,t,pool):
        with torch.no_grad():
            features = data.features(ids,t,pool)
        return actor(features,t,pool)
    shuffle = torch.Generator().manual_seed(actor_seed+1000)
    roll = torch.Generator(device=device).manual_seed(actor_seed+2000)
    counts = dict(steps=0,decisions=0,visits=0,forecasts=0)
    history = []
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    started = perf_counter()
    for epoch in range(1,(1 if a.smoke else EPOCHS)+1):
        total, seen = 0., 0
        schedule = batches(data,data.train_ids,shuffle)
        for n,ids in schedule[:1] if a.smoke else schedule:
            optimizer.zero_grad(set_to_none=True)
            weights = data.weights(n)
            assert weights.shape==(n,) and abs(weights.sum().item()-1)<1e-5 and weights[-1]>0
            res = sampler.sampled_risk(logits,data.cost,ids,weights,budget=data.budget,paths=K,generator=roll)
            loss = res.loss.mean()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            counts['steps'] += 1
            counts['decisions'] += K*n*len(ids)
            counts['visits'] += res.sampled_queries
            counts['forecasts'] += res.forecasts
            total += float(loss.detach())*len(ids)
            seen += len(ids)
        if not a.smoke:
            assert seen==len(data.train_ids)
        history.append(dict(epoch=epoch,loss=total/seen,seconds=perf_counter()-started,last_grad_norm=float(norm)))
        if epoch in (1,2,5,10,15,20,25,30):
            print('TRAIN',history[-1],counts,flush=True)
    sync(device)
    meta.update(counts,history=history,seconds=perf_counter()-started,
                peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None)
    actor.eval()
    torch.save(actor.state_dict(),out/'policy.pt')
    if a.smoke:
        data.eval_ids = torch.cat([data.eval_ids[data.steps[data.eval_ids]==n][:4]
                                   for n in data.steps[data.eval_ids].unique()])
    scores = evaluate(data,logits,torch.Generator(device=device).manual_seed(actor_seed+3000))
    np.savez_compressed(out/'records.npz',**scores)
    meta.update(policy=digest(out/'policy.pt'),records=digest(out/'records.npz'),
                means={k:float(v.mean()) for k,v in scores.items() if v.ndim==1 and k not in ('row','group','steps')})
    (out/'scores.tmp').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    (out/'scores.tmp').replace(out/'scores.json')
    print('DONE',a.env,a.variant,a.seed,meta['means'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('env',choices=('gate','motion','pusht','fetch'))
    parser.add_argument('variant')
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    main(parser.parse_args())
