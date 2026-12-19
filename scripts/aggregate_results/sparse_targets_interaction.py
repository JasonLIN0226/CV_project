"""Paired target contrasts across starts and time-matched static/dynamic holds."""
from pathlib import Path
import json
import numpy as np
import torch
from scripts.aggregate_results import sparse_targets as P
from scripts.aggregate_results import sparse_targets_report as R

G,H,C,OUT,V = P.G,P.H,P.C,P.OUT,P.V
CONDS = ("native","static","changing","static_minus_native","changing_minus_static","changing_minus_native")
ART = OUT/"interactions.json"


def estimate(x):
    v = G.paired(x)
    v["leave_one_out"] = [float(np.delete(x,j,0).mean()) for j in range(3)]
    return v


@torch.no_grad()
def study():
    torch.set_num_threads(1)
    log = {}
    held = H.S.load(G.OUT/"hold_replay.json",log)
    enc = H.S.load(G.OUT/"hold_encode.json",log)
    moving = H.S.load(G.OUT/"changes_replay.json",log)
    assert not held["errors"] and not moving["errors"]
    assert all(G.sha(G.ROOT/p)==h for f in (held,moving) for p,h in f["hashes"].items())
    assert enc["script"]==G.sha(G.ROOT/"scripts/encode/acquisition_sparse_hold.py")
    one,two = held["versions"][V],moving["versions"][V]
    for k in ("query","marker","ids","validation_sha256"):
        assert one[k]==two[k]
    ref = G.read(P.S.ARCHIVE/"mixed16_17.json")
    val,_,basis = C.inputs(V,ref)
    static = H.extend(val,one,192,H.project(V,basis,enc[V]))
    changing = H.extend(val,two,192,P.D.features(two,ref["fit"]["signature"]["basis"])[0])
    assert torch.equal(static["actions"],changing["actions"])
    assert torch.equal(static["q"],changing["q"])
    assert torch.equal(static["p"][:,:43],changing["p"][:,:43])
    raw_static = dict(static,p=static["p"].clone())
    diff = (static["p"][:,235:]-changing["p"][:,235:]).abs()
    locations = (diff.amax(-1)>0).nonzero().tolist()
    assert locations==[[81,1],[82,1],[83,1]] and float(diff.max())<1e-5
    images = [np.load(C.CACHE/p,mmap_mode="r") for p in ("hold_new_v5c.npy","changes_new_v5c.npy")]
    for j,t in locations:
        a,b = [r["delays"]["192"]["frame_map"][j][235+t] for r in (one,two)]
        assert a<0 and b<0
        np.testing.assert_array_equal(images[0][-1-a],images[1][-1-b])
        static["p"][j,235+t] = changing["p"][j,235+t]
    assert torch.equal(static["p"][:,235:],changing["p"][:,235:])
    audit = dict(locations=locations,maximum=float(diff.max()),changed_pairs=0,loss_diff=0.)
    result = {}
    raw = {}
    gs = {}
    marked = torch.tensor(one["marker"])
    for arm in R.LABELS:
        main = H.S.load(OUT/f"{arm}_results.json",log)
        assert main["source"]==G.sha(Path(P.__file__))
        raw[arm] = []
        for seed,row in zip(G.SEEDS,main["rows"],strict=True):
            assert row["seed"]==seed
            _,world,models,check = P.verified_pair(arm,seed)
            assert check==row["audit"]
            baseline = H.score(raw_static,*world,basis,val["target"],models,marked,192)
            output = {}
            for label,stream in (("static",static),("changing",changing)):
                sc = H.score(stream,*world,basis,val["target"],models,marked,192)
                output[label] = {n:sc[n] for n in R.NAMES}
                if label=="changing":
                    assert all(sc[n]==row["conditions"]["192"][n] for n in R.NAMES)
                else:
                    for name in R.NAMES:
                        audit["changed_pairs"] += sum(a!=b for a,b in zip(sc[name]["kept"],baseline[name]["kept"]))
                        audit["loss_diff"] = max(audit["loss_diff"],float(np.max(np.abs(np.subtract(sc[name]["loss"],baseline[name]["loss"])))))
            output["native"] = {n:row["conditions"]["0"][n] for n in R.NAMES}
            raw[arm].append(output)
        gs[arm] = {}
        result[arm] = {}
        for metric in ("loss","hit"):
            def pair(k):
                return np.array([np.subtract(r[k]["observed"][metric],r[k]["imitation"][metric]) for r in raw[arm]])
            a,b,c = [pair(l) for l in CONDS[:3]]
            np.testing.assert_allclose(c-a,(b-a)+(c-b))
            gs[arm][metric] = dict(zip(CONDS,(a,b,c,b-a,c-b,c-a)))
            result[arm][metric] = {k:estimate(v) for k,v in gs[arm][metric].items()}
    for tag,warm,cold in (("start16","mixed16","cold16"),("start4","warm4","cold4")):
        result[tag] = {m:{k:estimate(gs[warm][m][k]-gs[cold][m][k]) for k in CONDS} for m in ("loss","hit")}
    return dict(summary=result,raw=raw,sources=log,audit=audit,script=G.sha(Path(__file__)),plan=G.sha(OUT/"interaction_plan.md"))


def render(obj):
    title = dict(R.LABELS,start16="Start difference · 16",start4="Start difference · 4")
    lines = ["# Does the advantage change with the starting policy?", "",
        "[Post hoc design](interaction_plan.md) · [Matched traces and intervals](interactions.json) · [Same-time physical replay](../acquisition_sparse_20261214/changes_replay.md)", "",
        "Each gap is observed − imitation. The start difference is that gap with supervised initialization minus the gap from random weights. A positive MSE gap favors imitation. A positive retention gap favors observed training. Static and changing holds use identical commands and timing. The native comparison has no inserted wait. All figures measure the last query.", ""]
    for m,name in [("loss","Final MSE"),("hit","Marker retention in percentage points")]:
        lines += ["## "+name,"","| Start · paths | Native [95%] | Static +192 [95%] | Changing +192 [95%] |",
                  "|---|---:|---:|---:|"]
        for keys in (CONDS[:3],CONDS[3:]):
            if keys[0]==CONDS[3]:
                lines += ["","| Change in gap | Static − native [95%] | Changing − static [95%] | Changing − native [95%] |","|---|---:|---:|---:|"]
            for arm in ("mixed16","cold16","start16","warm4","cold4","start4"):
                lines.append("| "+title[arm]+" | "+" | ".join(R.fmt(obj["summary"][arm][m][k],m=="hit") for k in keys)+" |")
    lines += ["","## Dependence on the three fitted seeds","","Each estimate below leaves out one fitted world model and its paired selector seed for all four conditions. The endpoint is changing +192 final MSE. This check does not generate new training replicates.", "",
              "| Start · paths | Omit 17,113 | Omit 29,127 | Omit 43,149 |","|---|---:|---:|---:|"]
    for arm,v in obj["summary"].items():
        lines.append("| "+title[arm]+" | "+" | ".join(f"{e:+.5f}" for e in v["loss"]["changing"]["leave_one_out"])+" |")
    lines += ["","Resampling uses 32 physical families and 20,000 paired draws. Both targets, initializations, hold conditions, all siblings and fitted seeds travel together. Intervals are exploratory and condition on the fitted seeds. The CPU and H200 groups also differ in path count. Cross-group comparisons cannot isolate path count.", ""]
    a = obj["audit"]
    lines += [f'The two independent encodings of the same RGB at step 236 of family 027 differed by at most {a["maximum"]:.3g} after projection. We verified identical pixels and used the changing-condition vector for both streams at that step. Relative to replaying the original static encoding this changed {a["changed_pairs"]} retained pairs. Maximum absolute change in final MSE was {a["loss_diff"]:.3g}. The two streams now match exactly on all features outside the hold.',""]
    return "\n".join(lines)


if __name__=="__main__":
    result = study()
    with ART.open("x") as file:
        json.dump(result,file,allow_nan=False)
    with ART.with_suffix(".md").open("x") as file:
        file.write(render(result))
