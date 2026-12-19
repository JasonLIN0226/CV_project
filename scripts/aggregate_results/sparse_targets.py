"""Paired replay and error attribution for the two target arms."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.aggregate_results import acquisition_sparse_changes as D
from scripts.train_scorer import sparse_targets as S

A,G,H,C = D.A,D.G,D.H,D.C
V,OUT = S.V,S.OUT


def verified_pair(arm,seed):
    name = f"{arm}_{seed}"
    new = G.read(OUT/(name+".json"))
    old = G.read(S.ARCHIVE/(name+".json"))
    assert new["families"]==old["families"] and old["development"]==new["development"]
    assert len(set(new["families"]))==32
    assert all(len(set(new["families"][i:i+3]))==1 for i in range(0,96,3))
    models = {}
    audit = {}
    data = C.inputs(V,old)
    world = C.world(V,seed,old)
    for key,obj in [("observed",old),("imitation",new)]:
        f = obj["fit"]
        sig = f["signature"]
        for k in ("actor","arm","version","seed","gpu","torch","world","basis","initial"):
            assert sig[k]==old["fit"]["signature"][k]
        assert all(G.sha(G.ROOT/p)==sha for p,sha in sig["source"].items())
        info = f["train"]
        assert info["order"]==old["fit"]["train"]["order"] and len(info["curve"])==30
        assert info["counts"]["updates"]==1350
        for k in ("sampled_queries","selector_calls","active_decisions","paths","base_calls","selector_batches"):
            assert info["counts"][k]==old["fit"]["train"]["counts"][k]
        path = (OUT/(name+".pt") if key=="imitation" else
                (C.CACHE/f"{arm}_{V}_{seed}.pt" if arm.endswith("4") else
                 C.CACHE/"weights"/V/str(seed)/(arm+".pt")))
        state = C.verified(path,f["checkpoint"])
        net = A.F.R.Scorer().eval().requires_grad_(False)
        net.load_state_dict(state)
        models[key] = (net,f["checkpoint"],obj["scores"])
        G.trace(obj["scores"],data[0]["q"].numpy())
        audit[key] = C.replay(data,world,obj["scores"],state if arm.endswith("4") else None)
        audit[key].update(counts=info["counts"],seconds=info["seconds"],reference=f.get("reference",{}),
                          selector=f["checkpoint"],world=sig["world"],initial=sig["initial"],job=f["job"])
    assert audit["imitation"]["reference"]["full_calls"]*30==audit["observed"]["counts"]["base_calls"]
    return data,world,models,audit


def diagnostics(d,world,b,truth,scores):
    base,adapter = world
    q = d["q"]
    rows = torch.arange(len(q))
    ctx = A.context(d,rows,q)
    backbone = base(ctx)
    full = S.I.reference(d,base,adapter)
    decode = lambda z: (z@b["basis"].T+b["offset"]).double()
    f,y = decode(full),truth.double()
    def pred(key):
        idx = torch.tensor(scores[key]["kept"])
        mask = torch.ones_like(idx,dtype=torch.bool)
        mem = A.slots(d,rows,q,idx,mask)
        forecast = decode(backbone+adapter(ctx,mem,mask))
        np.testing.assert_allclose((forecast-y).square().mean(-1).numpy(),scores[key]["horizon"],atol=1e-5)
        return forecast
    o,i = pred("observed"),pred("imitation")
    fit = ((o-f).square()-(i-f).square()).mean(-1)
    correction = 2*((o-i)*(f-y)).mean(-1)
    delta = ((o-y).square()-(i-y).square()).mean(-1)
    torch.testing.assert_close(delta,fit+correction,atol=1e-11,rtol=1e-11)
    return dict(full=(f-y).square().mean((1,2)).tolist(),fit=fit.mean(1).tolist(),
                correction=correction.mean(1).tolist(),delta=delta.mean(1).tolist(),
                forecast_separation=(o-i).square().mean((1,2)).tolist(),
                same_pair=[int(a==b) for a,b in zip(scores["observed"]["kept"],scores["imitation"]["kept"])])


@torch.no_grad()
def evaluate(arm):
    torch.set_num_threads(1)
    mapping = G.read(G.OUT/"changes_replay.json")
    assert not mapping["errors"] and all(G.sha(G.ROOT/p)==h for p,h in mapping["hashes"].items())
    mapping = mapping["versions"][V]
    packet = G.read(S.ARCHIVE/f"{arm}_17.json")
    extra,_ = D.features(mapping,packet["fit"]["signature"]["basis"])
    rows = []
    for seed in G.SEEDS:
        data,world,models,audit = verified_pair(arm,seed)
        val,_,b = data
        assert val["q"].tolist()==mapping["query"]
        marks = torch.tensor(mapping["marker"])
        row = dict(seed=seed,audit=audit,conditions={})
        for delay in (0,64,192):
            d = H.extend(val,mapping,delay,extra)
            score = H.score(d,*world,b,val["target"],models,marks,delay)
            record = {name:score[name] for name in models}
            if not delay:
                for name in models:
                    assert not record[name]["replay_differences"]
                    record[name]["mixed"] = models[name][2]["mixed"]
            record["analysis"] = diagnostics(d,world,b,val["target"],record)
            row["conditions"][str(delay)] = record
        rows.append(row)
    summary = {}
    for key in rows[0]["conditions"]:
        def field(name,k):
            return np.array([row["conditions"][key][name][k] for row in rows])
        measures = {}
        for metric in ["loss","hit"]+([] if key!="0" else ["mixed"]):
            a,c = field("observed",metric),field("imitation",metric)
            measures[metric] = dict(observed=G.paired(a),imitation=G.paired(c),gap=G.paired(a-c))
        for name in rows[0]["conditions"][key]["analysis"]:
            measures[name] = G.paired(field("analysis",name))
        np.testing.assert_allclose(measures["loss"]["gap"]["mean"],measures["delta"]["mean"],atol=1e-6)
        summary[key] = measures
    return dict(summary=summary,rows=rows,source=G.sha(Path(__file__)),plan=G.sha(OUT/"diagnostic.md"))


if __name__=="__main__":
    for arm in sys.argv[1:]:
        result = evaluate(arm)
        print(arm,result["summary"]["192"]["loss"]["gap"]["mean"],flush=True)
        with (OUT/(arm+"_results.json")).open("x") as handle:
            json.dump(result,handle,allow_nan=False)
