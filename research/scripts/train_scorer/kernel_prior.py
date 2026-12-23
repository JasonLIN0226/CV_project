"""Initialize the sampled backward actor from a frozen policy-gradient checkpoint."""
import argparse
from importlib import import_module
import json
import os
import resource
from time import perf_counter

import torch
from torch import nn

from scripts.train_scorer import kernel_transfer as transfer, kernel_actor as ka
from scripts.train_scorer import backward_actor as bw, unified_retention as base, unified_tuned as tuned


ROOT = ka.ROOT.parent/"prior"


class PriorActor(nn.Module):
    def __init__(self, prior, enc, policy):
        super().__init__()
        self.prior, self.enc, self.policy = prior,enc,policy
        self.register_buffer("coefficient",torch.ones((),dtype=torch.float64))

    def evaluate(self, x, clock, pool):
        g = self.prior(x,clock,pool).double()
        z = self.policy.embed(self.enc(x))
        return z,g

    def forward(self, x, clock, pool):
        return torch.cat([self.coefficient*self.prior(a,t,m).double()+self.policy(self.enc(a),t,m)
                          for a,t,m in zip(x.split(2048),clock.split(2048),pool.split(2048),strict=True)])


def make_actor(old, points, config, nmax):
    neural = tuned.Actor(old["feature_dim"],old["config"])
    return PriorActor(neural,ka.Encoder(points,config["scale"]),
                      bw.Policy(24,nmax,config["extra"],old["actor_seed"])).eval().requires_grad_(False)


def load_prior(cell,seed,data,config):
    env = cell.split("/")[0]
    directory = tuned.ROOT/"fits"/cell/str(seed)
    old = json.loads((directory/"scores.json").read_text())
    settings,selection = tuned.locked(env)
    assert old["config"]==settings and old["selection"]==selection and old["sources"]==tuned.source_hashes(env)
    assert old["policy"]==base.digest(directory/"policy.pt")
    assert old["seed"]==seed and old["actor_seed"]==base.SEEDS[seed]
    assert old["ntrain"]==len(data.train_ids) and old["budget"]==data.budget
    points = ka.anchors(data,data.train_ids,old["actor_seed"])
    actor = make_actor(old,points,config,int(data.steps[data.train_ids].max()))
    actor.prior.load_state_dict(torch.load(directory/"policy.pt",map_location="cpu",weights_only=True))
    return actor,old


class Costs:
    def __init__(self,data):
        self.features,self.weights,self.budget = data.features,data.weights,data.budget
        self.cost = transfer.Chunked(data,None).cost


def train(data,actor,seed,config):
    ids,b,k = data.train_ids,data.budget,base.K
    lengths = data.steps[ids]
    nmax = int(lengths.max())
    generator = torch.Generator().manual_seed(base.SEEDS[seed]+2000)
    policy = actor.policy
    basis = policy.basis(torch.arange(nmax))
    counts = dict(decisions=0,visits=0,forecasts=0)
    for j in range(config["passes"]):
        assert float(actor.coefficient)==.5**j
        paths = {n:bw.roll(Costs(data),ids[lengths==n],n,actor,k,j,generator)
                 for n in lengths.unique().tolist()}
        for n,path in paths.items():
            counts["forecasts"] += path["calls"]
            counts["visits"] += path["visits"]
            counts["decisions"] += n*len(path["rows"])
        new = torch.empty(nmax,*policy.weights.shape[1:],dtype=torch.float64)
        for t in reversed(range(nmax)):
            features,targets,pools = [],[],[]
            for n,path in paths.items():
                if n<=t:
                    continue
                rows = path["rows"]
                clock = torch.full_like(rows,t)
                pool = torch.cat((path["mem"][t],(clock+b)[:,None]),1)
                blocks = [actor.evaluate(data.features(r,c,p),c,p) for r,c,p in
                          zip(rows.split(2048),clock.split(2048),pool.split(2048),strict=True)]
                z = torch.cat([part[0] for part in blocks])
                g = torch.cat([part[1] for part in blocks])
                slots = torch.arange(b)
                a = path["drops"][t][:,None]
                remain = z[torch.arange(len(rows))[:,None],slots+(slots>=a).long()]
                features.append(bw.cross(remain))
                y = path["cost"][t]
                targets.append(y if t+1==n else y+path["future"])
                pools.append((path,z,g))
            w = bw.ridge(torch.cat(features),torch.cat(targets),config["ridge"])
            old = torch.einsum("i,ijk->jk",basis[t],policy.weights)
            new[t] = .5*(old-w/config["temp"])
            for path,z,g in pools:
                q = bw.energies(z,w)
                scores = .5*actor.coefficient*g + bw.energies(z,new[t])
                torch.testing.assert_close(scores[:10],.5*(actor.coefficient*g[:10]+bw.energies(z[:10],old)
                                           -q[:10]/config["temp"]),rtol=1.e-7,atol=1.e-8)
                path["future"] = (scores.softmax(1)*q).sum(1)
        w = torch.linalg.lstsq(basis,new.flatten(1)).solution
        policy.weights.copy_(w.view_as(policy.weights))
        actor.coefficient.mul_(.5)
        assert torch.isfinite(policy.weights).all()
        print("Prior pass",j+1,seed,counts,flush=True)
    return counts


@torch.no_grad()
def run(cell, seed):
    env,variant = cell.split("/")
    adapter = import_module("scripts.train_scorer.unified_"+env)
    config,selection,sources = transfer.lock(adapter)
    sources["transfer.md"] = sources["protocol.md"]
    sources["protocol.md"] = base.digest(ROOT/"protocol.md")
    sources["kernel_prior.py"] = base.digest(__file__)
    out = ROOT/("physical/fits/kernel" if env=="fetch" else "fits/"+cell)/str(seed)
    if (out/"scores.json").exists():
        raise FileExistsError(out)
    print("START",cell,seed,flush=True)
    data = adapter.load(variant,seed,torch.device("cpu"))
    ids = data.train_ids
    assert data.budget==2 and not torch.isin(data.groups[ids],data.groups[data.eval_ids]).any()
    start = perf_counter()
    actor,old = load_prior(cell,seed,data,config)
    counts = train(data,actor,seed,config)
    seconds = perf_counter()-start
    assert float(actor.coefficient)==.125
    meta = dict(**counts,seed=seed,actor_seed=base.SEEDS[seed],name="kernel",seconds=seconds,
                steps=int(data.steps[ids].max())*config["passes"],env=env,variant=variant,sources=sources,
                train_units=data.groups[ids].unique().tolist(),config=config,budget=data.budget,
                parameters=sum(v.numel() for v in actor.state_dict().values()),input_dim=old["feature_dim"],
                length=int(data.steps[ids].max()),selection=selection,epochs=config["passes"],paths=base.K,
                device="cpu",ntrain=len(ids),neval=len(data.eval_ids),torch=torch.__version__,feature_dim=24,
                world_sha256=getattr(data,"world_sha256",None),smoke=False,job=os.getenv("SLURM_JOB_ID"),
                peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                prior={key:old[key] for key in ("policy","selection","epochs","seconds","forecasts","visits",
                                                 "decisions","parameters","config")})
    meta["peak_bytes"] = meta["peak_rss_kb"]*1024
    def score(rows,t,pool):
        return actor(data.features(rows,t,pool),t,pool)
    tuned.evaluate(data,out,actor,score,meta)
    if env=="gate":
        work = adapter.paths()[1]
        reference = json.loads((work/"reference.json").read_text())
        assets = adapter._assets(torch.device("cpu"))
        assert reference["holdout"]==base.digest(work/"manifest.json")
        assert reference["adapter"]==sources["unified_gate.py"]
        assert reference["seeds"][str(seed)]["predictor"]==assets.predictor_sha256[seed]
        data = adapter.Gate(assets,seed,adapter._holdout(assets,tuple(adapter.SPLITS)))
        meta.update(variant="both",training_variant="validation",evaluation_job=os.getenv("SLURM_JOB_ID"),
                    validation_records=meta["records"],holdout=reference["holdout"],neval=len(data.eval_ids))
        tuned.evaluate(data,ROOT/"fits/gate/both"/str(seed),actor,score,meta,out/"policy.pt")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell",choices=tuned.CELLS)
    run(p.parse_args().cell,list(base.SEEDS)[int(os.environ["SLURM_ARRAY_TASK_ID"])])
