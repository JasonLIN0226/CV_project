"""Separate errors in shared and sibling-specific outcomes under two sampled policies."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scripts.aggregate_results import sparse_targets as P

G,A,C,OUT = P.G,P.A,P.C,P.OUT


def components(error):
    e = error.double().reshape(-1,3,*error.shape[1:])
    center = e.mean(1,keepdim=True)
    def mse(x):
        return x.expand_as(e).flatten(2).square().mean(2).flatten()
    values = dict(loss=mse(e),shared=mse(center),centered=mse(e-center))
    torch.testing.assert_close((values["loss"]-values["shared"]-values["centered"]).view(-1,3).mean(1),
                               torch.zeros(len(e),dtype=e.dtype),rtol=0.,atol=1e-12)
    return values


@torch.no_grad()
def score(d,b,world,truth,record):
    base,adapter = world
    rows = torch.arange(96)
    q = d["q"]
    ctx = A.context(d,rows,q)
    recent = base(ctx)
    for x in [ctx,q,d["actions"]]:
        assert torch.equal(x,x[::3].repeat_interleave(3,0))
    measure = lambda v: components((v@b["basis"].T+b["offset"]).double()-truth.double())
    all_scores = {"recent":measure(recent)}
    for name in ("empty","full","observed","imitation"):
        if name in ("full","empty"):
            idx,valid = A.slot_indices(q,name)
        else:
            idx = torch.tensor(record[name]["kept"])
            valid = torch.ones_like(idx,dtype=torch.bool)
        mem = A.slots(d,rows,q,idx,valid)
        score_one = lambda z: measure(recent+adapter(ctx,z,valid))
        clean = score_one(mem)
        donors = []
        for j in (1,2):
            donor = rows.view(32,3).roll(j,1).flatten()
            new = A.slots(d,donor,q,idx,valid)
            assert torch.equal(new[...,128:],mem[...,128:])
            donors.append(score_one(new))
        swap = {k:.5*(donors[0][k]+donors[1][k]) for k in clean}
        if name=="empty":
            assert torch.equal(clean["loss"],swap["loss"])
        else:
            target = record["analysis"]["full"] if name=="full" else record[name]["loss"]
            np.testing.assert_allclose(clean["loss"],target,atol=1e-5)
        all_scores[name] = clean
        all_scores[name+"_correct_minus_swap"] = {k:clean[k]-swap[k] for k in clean}
    for name,ref in (("observed","imitation"),("observed","empty"),("imitation","empty"),("full","empty"),
                     ("observed_correct_minus_swap","imitation_correct_minus_swap")):
        all_scores[name+"_minus_"+ref] = {k:v-all_scores[ref][k] for k,v in all_scores[name].items()}
    return {k:{tag:x.tolist() for tag,x in v.items()} for k,v in all_scores.items()}


def estimate(arm):
    torch.set_num_threads(1)
    path = OUT/f"{arm}_results.json"
    main = G.read(path)
    assert main["source"]==G.sha(Path(P.__file__))
    mapping = G.read(G.OUT/"changes_replay.json")["versions"][P.V]
    packet = G.read(P.S.ARCHIVE/f"{arm}_17.json")
    extra,_ = P.D.features(mapping,packet["fit"]["signature"]["basis"])
    val,_,b = C.inputs(P.V,packet)
    d = P.H.extend(val,mapping,192,extra)
    cells = []
    for seed,row in zip(G.SEEDS,main["rows"],strict=True):
        assert row["seed"]==seed
        world = C.world(P.V,seed,G.read(P.S.ARCHIVE/f"{arm}_{seed}.json"))
        cells.append(score(d,b,world,val["target"],row["conditions"]["192"]))
    stats = {a:{key:G.paired(np.array([r[a][key] for r in cells])) for key in cells[0][a]} for a in cells[0]}
    for v in stats.values():
        np.testing.assert_allclose(np.array(v["shared"]["families"])+v["centered"]["families"],
                                   v["loss"]["families"],atol=1e-11)
    return dict(scores=stats,source=G.sha(Path(__file__)),replay=G.sha(path),plan=G.sha(OUT/"content_plan.md"))


if __name__=="__main__":
    for arm in sys.argv[1:]:
        output = estimate(arm)
        for k,v in output["scores"].items():
            if k in ("recent","full","empty","observed","imitation","observed_minus_imitation","observed_correct_minus_swap","imitation_correct_minus_swap"):
                print(arm,k,[round(m["mean"],6) for m in v.values()],v["loss"]["ci"])
        with (OUT/f"{arm}_content.json").open("x") as f:
            json.dump(output,f,allow_nan=False)
