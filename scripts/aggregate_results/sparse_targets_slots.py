"""After deployment, cross display and companion records for matched sampled fits."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.aggregate_results import sparse_targets as P

G,A,C,OUT = P.G,P.A,P.C,P.OUT


def ratio(x,mask):
    n = np.where(mask,x,0.).reshape(3,32,3).sum((0,2))
    d = mask.reshape(3,32,3).sum((0,2))
    denom = d[G.WEIGHTS].sum(1)
    valid = denom>0
    if not np.any(valid):
        return None
    draws = n[G.WEIGHTS].sum(1)[valid]/denom[valid]
    return dict(mean=float(n.sum()/d.sum()),ci=np.percentile(draws,[2.5,97.5]).tolist(),
                count=int(d.sum()),draws=int(valid.sum()))


def parts(oo,oi,io,ii):
    display = .5*((oi-ii)+(oo-io))
    companion = .5*((io-ii)+(oo-oi))
    np.testing.assert_allclose(display+companion,oo-ii,atol=1e-12)
    return display,companion


def marked(indices,marks):
    assignment = (indices[:,:,None]==marks[:,None,:]).any(-1)
    count = assignment.sum(1)
    rows = np.arange(len(indices))
    return count,indices[rows,assignment.argmax(1)],indices[rows,(~assignment).argmax(1)]


def cross(d,world,b,y,mask,display,other):
    base,adapter = world
    rows = torch.tensor(np.flatnonzero(mask))
    result = np.zeros(len(mask))
    if len(rows):
        q = d["q"][rows]
        ctx = A.context(d,rows,q)
        slots = torch.tensor(np.sort(np.column_stack((display[mask],other[mask])),axis=1).copy())
        assert ((slots[:,0]<slots[:,1])&(slots[:,1]<=q-4)).all()
        valid = torch.ones_like(slots,dtype=torch.bool)
        pred = base(ctx)+adapter(ctx,A.slots(d,rows,q,slots,valid),valid)
        result[mask] = ((pred@b["basis"].T+b["offset"]).double()-y[rows].double()).square().mean((1,2)).numpy()
    return result


@torch.no_grad()
def evaluate(arm):
    torch.set_num_threads(1)
    path = OUT/f"{arm}_results.json"
    main = G.read(path)
    assert main["source"]==G.sha(Path(P.__file__))
    mapping = G.read(G.OUT/"changes_replay.json")["versions"][P.V]
    marks = np.array(mapping["marker"])
    packet = G.read(P.S.ARCHIVE/f"{arm}_17.json")
    extra,_ = P.D.features(mapping,packet["fit"]["signature"]["basis"])
    val,_,b = C.inputs(P.V,packet)
    d = P.H.extend(val,mapping,192,extra)
    entries = []
    for seed,row in zip(G.SEEDS,main["rows"],strict=True):
        assert row["seed"]==seed
        world = C.world(P.V,seed,G.read(P.S.ARCHIVE/f"{arm}_{seed}.json"))
        record = row["conditions"]["192"]
        o,i = (record[k] for k in ("observed","imitation"))
        no,mo,co = marked(np.array(o["kept"]),marks)
        ni,mi,ci = marked(np.array(i["kept"]),marks)
        np.testing.assert_array_equal(no>0,o["hit"])
        np.testing.assert_array_equal(ni>0,i["hit"])
        one = (no==1)&(ni==1)
        h = {k:np.array(v) for k,v in record["analysis"].items()}
        delta,fit = h["delta"],h["fit"]
        direct = lambda a,b_: cross(d,world,b,val["target"],one,a,b_)
        oo,oi,io,ii = direct(mo,co),direct(mo,ci),direct(mi,co),direct(mi,ci)
        np.testing.assert_allclose(oo[one],np.array(o["loss"])[one],atol=1e-5)
        np.testing.assert_allclose(ii[one],np.array(i["loss"])[one],atol=1e-5)
        disp,comp = parts(oo,oi,io,ii)
        np.testing.assert_allclose((disp+comp)[one],delta[one],atol=1e-5)
        strict = (abs(delta)>1e-6)&(abs(fit)>1e-6)
        entries.append(dict(both=(no>0)&(ni>0),only_o=(no>0)&(ni==0),only_i=(no==0)&(ni>0),
                            neither=(no==0)&(ni==0),one=one,common_marker=mo==mi,common_other=co==ci,
                            display=disp,companion=comp,rest=np.where(one,0.,delta),strict=strict,
                            flip=strict&((delta>0)!=(fit>0)),o_full=np.array(o["loss"])-h["full"],
                            i_full=np.array(i["loss"])-h["full"],delta=delta))
    a = {k:np.stack([e[k] for e in entries]) for k in entries[0]}
    plain = {k:G.paired(v) for k,v in a.items() if not k.startswith("common")}
    assert np.all(sum(a[k].astype(int) for k in ("both","only_o","only_i","neither"))==1)
    np.testing.assert_allclose(a["display"]+a["companion"]+a["rest"],a["delta"],atol=1e-5)
    conditional = {k:ratio(a[k],a["one"]) for k in ("common_marker","common_other","display","companion","delta")}
    conditional["ranking"] = ratio(a["flip"],a["strict"])
    return dict(plain=plain,conditional=conditional,forecasts=4*int(a["one"].sum()),
                source=G.sha(Path(__file__)),plan=G.sha(OUT/"slots.md"),scores=G.sha(path))


if __name__=="__main__":
    for arm in sys.argv[1:]:
        result = evaluate(arm)
        with (OUT/f"{arm}_slots.json").open("x") as handle:
            json.dump(result,handle,allow_nan=False)
        print(arm,result["conditional"])
