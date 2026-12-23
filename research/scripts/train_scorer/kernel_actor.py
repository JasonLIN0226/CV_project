"""Observation-space kernel features for the sampled backward actor."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from scripts.train_scorer import backward_actor as bw, unified_fetch, unified_retention as base, unified_tuned as tuned


ROOT = bw.ROOT.parent/"kernel"
CONFIGS = [dict(scale=s, ridge=r, extra=0, temp=.01, passes=3) for s in (.3,.6) for r in (.1,10.)]


def kernel(x,landmarks,scale):
    ds = x.square().sum(-1,keepdim=True)+landmarks.square().sum(-1)-2*(x @ landmarks.T)
    return (-ds.clamp_min(0)/(2*scale.square())).exp()


class Encoder(nn.Module):
    def __init__(self,points,s):
        super().__init__()
        scale = torch.pdist(points).median().clamp_min(1.e-4)*s
        vals,vec = torch.linalg.eigh(kernel(points.double(),points.double(),scale.double()))
        transform = vec[:,-24:]/vals[-24:].clamp_min(1.e-4).sqrt()
        self.register_buffer("landmarks",points)
        self.register_buffer("scale",scale)
        self.register_buffer("transform",transform.float())

    def forward(self,x):
        return kernel(x,self.landmarks,self.scale) @ self.transform


def anchors(data,ids,seed):
    g = torch.Generator().manual_seed(seed+781)
    rows = ids[torch.randint(len(ids),(256,),generator=g)]
    t = (torch.rand(len(rows),generator=g)*data.steps[rows]).long()
    pre = torch.stack([torch.randperm(int(k)+data.budget,generator=g)[:data.budget].sort().values for k in t])
    pool = torch.cat((pre,(t+data.budget)[:,None]),1)
    return data.features(rows,t,pool)[:,-1].clone()


class Transformed:
    def __init__(self,data,encoder):
        self.raw,self.encoder = data,encoder
        self.steps,self.budget,self.groups = data.steps,data.budget,data.groups
        self.weights,self.cost = data.weights,data.cost

    def features(self,rows,t,pool):
        return self.encoder(self.raw.features(rows,t,pool))


class Actor(nn.Module):
    def __init__(self,encoder,policy):
        super().__init__()
        self.encoder,self.policy = encoder,policy

    def forward(self,x,t,pool):
        return self.policy(self.encoder(x),t,pool)


def run(stage,idx):
    sources = {Path(p).name:base.digest(p) for p in
               (__file__,bw.__file__,unified_fetch.__file__,base.__file__,tuned.__file__,base.sampler.__file__,ROOT/"protocol.md")}
    if stage=="select":
        losses = []
        for i,cfg in enumerate(CONFIGS):
            vals = []
            for seed in tuned.DEV_SEEDS:
                row = json.loads((ROOT/"dev"/str(i)/str(seed)/"scores.json").read_text())
                assert row["sources"]==sources and row["config"]==cfg and row["seed"]==seed
                vals.append(row["loss"])
            losses.append(sum(vals)/len(vals))
        best = min(range(len(CONFIGS)),key=losses.__getitem__)
        tuned.save(ROOT/"selection.json",dict(sources=sources,index=best,config=CONFIGS[best],losses=losses))
        print("Selection",best,losses)
        return
    seed = tuned.DEV_SEEDS[idx%2] if stage=="dev" else list(base.SEEDS)[idx]
    data = unified_fetch.load("pickup",seed,torch.device("cpu"))
    if stage=="dev":
        ids,dev = tuned.dev_split(data)
        config = CONFIGS[idx//2]
        out = ROOT/"dev"/str(idx//2)/str(seed)
    else:
        lock = json.loads((ROOT/"selection.json").read_text())
        assert lock["sources"]==sources and lock["config"]==CONFIGS[lock["index"]]
        ids = data.train_ids
        out = ROOT/"fits"/"kernel"/str(seed)
        config = lock["config"]
    start = perf_counter()
    points = anchors(data,ids,base.SEEDS[seed])
    encoder = Encoder(points,config["scale"])
    policy,_,meta = bw.fit(Transformed(data,encoder),ids,seed,config)
    actor = Actor(encoder,policy)
    meta.update(name="kernel",seconds=perf_counter()-start,env="fetch",variant="pickup",sources=sources,
                parameters=sum(v.numel() for v in actor.buffers()),input_dim=points.size(-1))
    def score(rows,t,pool):
        return actor(data.features(rows,t,pool),t,pool)
    if stage=="dev":
        units,values = tuned.held_loss(data,dev,score)
        meta.update(units=units,losses=values,loss=sum(values)/len(values))
        tuned.save(out/"scores.json",meta)
        print("DEV",seed,meta["loss"])
    else:
        tuned.evaluate(data,out,actor,score,meta)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("dev","select","fit"))
    run(parser.parse_args().stage,int(os.getenv("SLURM_ARRAY_TASK_ID","0")))
