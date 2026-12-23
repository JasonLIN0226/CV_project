"""Group-held-out landmark and critic comparison with one lock for all environments."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from scripts.train_scorer import kernel_transfer as transfer, kernel_actor as ka
from scripts.train_scorer import backward_actor as bw, unified_retention as base, unified_tuned as tuned

ROOT = ka.ROOT.parent/"refinement"
SETTINGS = ("incoming", "pool", "relative")


def provenance(adapter):
    config,selection,sources = transfer.lock(adapter)
    sources["transfer.md"] = sources["protocol.md"]
    sources["protocol.md"] = base.digest(ROOT/"protocol.md")
    sources[Path(__file__).name] = base.digest(__file__)
    return config,selection,sources


def landmarks(data, ids, seed):
    g = torch.Generator().manual_seed(seed+781)
    rows = ids[torch.randint(len(ids),(256,),generator=g)]
    t = (torch.rand(len(rows),generator=g)*data.steps[rows]).long()
    pre = torch.stack([torch.randperm(int(k)+data.budget,generator=g)[:data.budget].sort().values for k in t])
    pool = torch.cat((pre,(t+data.budget)[:,None]),1)
    slot = torch.randint(data.budget+1,(len(rows),),generator=g)
    return data.features(rows,t,pool)[torch.arange(len(rows)),slot].clone()


def center(x):
    block = x.reshape(-1,base.K,*x.shape[1:])
    return (block - block.mean(1,keepdim=True)).reshape_as(x)


def relative_fit(data, ids, seed, config):
    b, k = data.budget, base.K
    lengths = data.steps[ids]
    nmax = int(lengths.max())
    g = torch.Generator().manual_seed(base.SEEDS[seed]+2000)
    actor = bw.Policy(24,nmax,config["extra"],base.SEEDS[seed])
    basis = actor.basis(torch.arange(nmax))
    counters = dict(decisions=0,visits=0,forecasts=0)
    for p in range(config["passes"]):
        paths = {n:bw.roll(data,ids[lengths==n],n,actor,k,p,g) for n in lengths.unique().tolist()}
        for n,path in paths.items():
            assert torch.equal(path["rows"].view(-1,k),ids[lengths==n,None].expand(-1,k))
            counters["forecasts"] += path["calls"]
            counters["visits"] += path["visits"]
            counters["decisions"] += n*len(path["rows"])
        new = torch.empty(nmax,*actor.weights.shape[1:],dtype=torch.float64)
        for t in reversed(range(nmax)):
            features,targets,pools = [],[],[]
            for n,path in paths.items():
                if n <= t:
                    continue
                rows = path["rows"]
                clock = torch.full_like(rows,t)
                pool = torch.cat((path["mem"][t],(clock+b)[:,None]),1)
                z = actor.embed(data.features(rows,clock,pool))
                slots = torch.arange(b)
                a = path["drops"][t][:,None]
                remain = z[torch.arange(len(rows))[:,None],slots+(slots>=a).long()]
                y = path["cost"][t]
                if t+1<n:
                    y = y + path["future"]
                features.append(center(bw.cross(remain)))
                targets.append(center(y))
                pools.append((path,z))
            w = bw.ridge(torch.cat(features),torch.cat(targets),config["ridge"])
            old = torch.einsum("i,ijk->jk",basis[t],actor.weights)
            new[t] = .5*(old-w/config["temp"])
            for path,z in pools:
                probs = bw.energies(z,new[t]).softmax(1)
                path["future"] = (probs*bw.energies(z,w)).sum(1)
        w = torch.linalg.lstsq(basis,new.flatten(1)).solution
        actor.weights.copy_(w.view_as(actor.weights))
        assert torch.isfinite(actor.weights).all()
        print("relative pass", p+1, seed, counters, flush=True)
    return actor,dict(**counters,feature_dim=24,seed=seed,actor_seed=base.SEEDS[seed],config=config,
                      steps=nmax*config["passes"],budget=b,job=os.getenv("SLURM_JOB_ID"),
                      train_units=data.groups[ids].unique().tolist())


def select():
    scores = {}
    hashes = {}
    for cell in tuned.CELLS:
        env = cell.split("/")[0]
        cfg,lock,sources = provenance(import_module("scripts.train_scorer.unified_"+env))
        scores[cell] = {}
        refs = None
        for setting in SETTINGS:
            vals = []
            for seed in tuned.DEV_SEEDS:
                path = ROOT/"dev"/cell/setting/str(seed)/"scores.json"
                m = json.loads(path.read_text())
                hashes[str(path.relative_to(ROOT))] = base.digest(path)
                assert m["selection"]==lock and m["sources"]==sources and m["config"]==cfg
                assert m["seed"]==seed and m["setting"]==setting
                assert m["env"]+"/"+m["variant"]==cell
                assert set(m["units"]).isdisjoint(m["train_units"])
                assert m["loss"]==float(np.mean(m["losses"])) and m["loss"]>0
                if refs is None:
                    refs = m["units"],m["train_units"]
                assert refs==(m["units"],m["train_units"])
                vals.append(m["loss"])
            scores[cell][setting] = sum(vals)/len(vals)
    def average(s):
        a,b,c,d,e = [scores[cell][s]/scores[cell]["incoming"] for cell in tuned.CELLS]
        return (a+b+(c+d)/2+e)/4
    ratio = {s:average(s) for s in SETTINGS}
    setting = min(ratio,key=ratio.get)
    print("LOCK", setting, ratio, scores,flush=True)
    tuned.save(ROOT/"selection.json",dict(setting=setting,ratio=ratio,scores=scores,hashes=hashes))


@torch.no_grad()
def run(stage, cell, idx):
    env, variant = cell.split("/")
    adapter = import_module("scripts.train_scorer.unified_"+env)
    config,selection,sources = provenance(adapter)
    dev = stage=="dev"
    if dev:
        seed = tuned.DEV_SEEDS[idx%2]
        setting = SETTINGS[idx//2]
        out = ROOT/"dev"/cell/setting/str(seed)
    else:
        seed = list(base.SEEDS)[idx]
        chosen = json.loads((ROOT/"selection.json").read_text())
        setting = chosen["setting"]
        if setting=="incoming":
            print("Reusing the direct transfer")
            return
        assert setting in SETTINGS
        for key,h in chosen["hashes"].items():
            assert h==base.digest(ROOT/key)
            if key.startswith("dev/"+cell+"/"):
                assert json.loads((ROOT/key).read_text())["sources"]==sources
        out = ROOT/("physical/fits/kernel" if env=="fetch" else "fits/"+cell)/str(seed)
    if (out/"scores.json").exists():
        raise FileExistsError(out)
    print("START", stage, cell, seed, setting,flush=True)
    data = adapter.load(variant,seed,torch.device("cpu"))
    ids,held = tuned.dev_split(data)
    if not dev:
        ids = data.train_ids
    start = perf_counter()
    points = (ka.anchors if setting=="incoming" else landmarks)(data,ids,base.SEEDS[seed])
    enc = ka.Encoder(points,config["scale"])
    task = transfer.Chunked(data,enc)
    if setting=="relative":
        policy,meta = relative_fit(task,ids,seed,config)
    else:
        policy,_,meta = bw.fit(task,ids,seed,config)
    actor = ka.Actor(enc,policy)
    meta.update(name="kernel",seconds=perf_counter()-start,env=env,variant=variant,sources=sources,
                parameters=sum(v.numel() for v in actor.buffers()),input_dim=points.size(-1),
                length=int(data.steps[ids].max()),selection=selection,epochs=config["passes"],paths=base.K,
                device="cpu",ntrain=len(ids),neval=len(data.eval_ids),torch=torch.__version__,
                world_sha256=getattr(data,"world_sha256",None),smoke=False,setting=setting,
                peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    meta["peak_bytes"] = meta["peak_rss_kb"]*1024
    def score(rows,t,pool):
        return actor(data.features(rows,t,pool),t,pool)
    if dev:
        units,losses = tuned.held_loss(data,held,score)
        meta.update(loss=float(np.mean(losses)),units=units,losses=losses)
        tuned.save(out/"scores.json",meta)
        print("DEV",cell,seed,setting,meta["loss"])
    else:
        meta["development_lock"] = base.digest(ROOT/"selection.json")
        tuned.evaluate(data,out,actor,score,meta)
        if env=="gate":
            transfer.ROOT = ROOT
            transfer.replay_gate(adapter,seed,meta,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("dev","select","fit"))
    parser.add_argument("cell",nargs="?",choices=tuned.CELLS)
    a = parser.parse_args()
    if a.stage=="select":
        select()
    else:
        run(a.stage,a.cell,int(os.environ["SLURM_ARRAY_TASK_ID"]))
