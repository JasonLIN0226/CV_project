"""Physical value of information for two-stage FetchPush delivery."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"runs/fetch_turn_20261214"
WORK = ROOT/"build/fetch_turn"
GOALS = np.arange(-30,31,15)
CASES = [(30,10),(20,10),(30,5),(20,5)]
SEEDS = (17,29,43)


def sha(p):
    with open(p,"rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def read(split):
    path = WORK/f"{split}.npz"
    r = json.loads((OUT/f"{split}.json").read_text())
    assert r["sha256"]==sha(path) and r["source"]==sha(ROOT/"scripts/evaluate/fetch_turn.py")
    assert r["protocol"]==sha(OUT/"protocol.md")
    b = dict(np.load(path))
    assert b["seed"].tolist()==r["seeds"]
    return b


def ci(x):
    x = np.asarray(x).reshape(len(x),-1).mean(1)
    draws = np.random.default_rng(191223).integers(0,len(x),(20000,len(x)))
    return dict(mean=float(x.mean()),ci=np.percentile(x[draws].mean(1),[2.5,97.5]).tolist(),
                families=x.tolist())


def measurements(b):
    tr = b["traces"]
    n = len(tr)
    assert tr.shape==(n,2,18,20,20,15)
    rel = tr[...,3:6]-b["history"][:,:,None,None,None,-1,3:6]
    angle = np.rad2deg(np.arctan2(tr[...,9],tr[...,6]))-np.array([0,90])[None,:,None,None,None]
    angle = (angle+180)%360-180
    outside = abs(tr[...,3:5]-b["table"][:,None,None,None,None,:2])>b["half"][:,None,None,None,None,:2]
    exits = (outside.any(-1)|(tr[...,5]<.39)).any(-1)
    bad = exits | (tr[...,-1,14]<np.cos(np.deg2rad(10)))
    angles = angle[...,-1]
    distance = np.linalg.norm(rel[...,-1,:]+[.09,0,0],axis=-1)
    error = abs((angles[...,None]-GOALS+180)%360-180)
    ids = b["order"]
    assert np.all((ids<8).sum(1)==4) and np.all(np.diff(np.sort(ids,1),axis=1)>0)
    source = np.where(ids<8,np.cumsum(ids<8,1)-1,np.cumsum(ids>=8,1)+3)
    def interleave(x):
        return np.take_along_axis(x[...,16:].transpose(0,2,1,3).reshape(n,18,8),source[:,None,:],axis=2)
    cal = interleave(angles)
    invalid = interleave(bad)
    code = np.where(invalid,15,(np.rint(cal/7.5)+7).clip(0,14)).astype(np.uint8)
    tokens = (16*ids[:,None,:]+code).astype(np.uint8)
    assert (tokens//16==ids[:,None,:]).all()
    first = np.concatenate((rel[:,:,:,:16:4,5,:2]*1000,angle[:,:,:,:16:4,5,None]),-1)
    assert np.all(tr[:,:,:,:16,:6].reshape(n,2,18,4,4,6,15)==tr[:,:,:,:16:4,None,:6])
    return dict(tokens=tokens,yaw=cal,invalid=invalid,distance=distance[...,:16],
                error=error[...,:16,:],bad=bad[...,:16],exits=exits,first=first,
                geometry=(b["history"][:,:,-1,3:5]-b["history"][:,:,-1,:2]+[.095,0])*1000)


def utility(m,mm,deg):
    return ((m["distance"]<mm*.001)&~m["bad"])[...,None] & (m["error"]<=deg)


def physics(y):
    n = len(y)
    assert y.shape==(n,2,18,16,5)
    state = y.any(3)
    common = y.mean(2).max(2)
    each_first = y.reshape(n,2,18,4,4,5).any(4)
    late = each_first.mean(2).max(2)
    best = state.mean(2)
    tie = (y==state[:,:,:,None,:]).all(2).any(2)
    prefix_tie = (each_first==state[:,:,:,None,:]).all(2).any(2)
    np.testing.assert_array_equal(tie,common==best)
    np.testing.assert_array_equal(prefix_tie,late==best)
    assert ((best>=late)&(late>=common)).all()
    metrics = dict(state=best,common=common,state_gain=best-common,no_common=~tie,
                   late_state=late,early_value=best-late,no_common_prefix=~prefix_tie)
    return {k:ci(v) for k,v in metrics.items()}


def run():
    m = measurements(read("dev"))
    stats = {}
    for mm,deg in CASES:
        res = physics(utility(m,mm,deg))
        stats[f"{mm}_{deg}"] = res
        print(mm,deg,{k:round(v["mean"]*100,2) for k,v in res.items()})
    with (OUT/"physics.json").open("x") as f:
        json.dump(dict(stats=stats,source=sha(__file__),probes_hash=hashlib.sha256(m["tokens"].tobytes()).hexdigest(),
                       data=sha(OUT/"dev.json"),delivery_exits=int(m["exits"][...,:16].sum()),
                       calibration_exits=int(m["exits"][...,16:].sum())),f,indent=2)


if __name__=="__main__":
    run()
