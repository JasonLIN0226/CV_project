"""Single-reach FetchSlide suffix bank. Training fixtures only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import json

import numpy as np

from scripts.evaluate import physical_fetch_load as M

L, P = M.L,M.P
TAPS = ((.25,8),(.25,9),(.30,7),(.35,6),(.40,5),(.45,5))
WORK = L.WORK/"servo"
GOALS = M.GOALS


def source(split):
    path = L.WORK/f"load_{split}.npz"
    record = json.loads((L.OUT/f"load_{split}.json").read_text())
    assert record["hashes"] == [L.sha(a) for a in (path,M.__file__,P.__file__,L.__file__,L.OUT/"load.md")]
    with np.load(path,allow_pickle=False) as bank:
        return {k:bank[k] for k in bank.files}


def subset(bank,i):
    return {k:bank[k][i] for k in ("seed","mu","insert","state","recent","trace")}


def motion(tap,k):
    v,n = TAPS[tap]
    s = L.SPEEDS[k]
    active = int(np.floor((4.45-n*v+1.e-12)/s))
    return np.r_[np.full(n,v),np.full(active,s),np.zeros(26-active-n)]


def measure(e,row,j,commands):
    P.track(e,row["recent"][j,3],row["mu"][j])
    x = L.shot(e,row["state"],0.,feedback=lambda t,history,u:commands[t])
    d = np.linalg.norm(x["end"][:3]-row["recent"][j,3:]-GOALS,axis=1)
    x.update(distance=d, success=(d<.05)&(not x["violation"]))
    assert len(x["trace"])==26 and np.sum(x["trace"][:,-1])<=4.45+1e-12
    return x


def bank(task):
    row, tap = task
    seed = int(row["seed"])
    if not 23100<=seed<23196:
        raise ValueError("Training only")
    file = WORK/f"tap_{tap}_{seed}.npz"
    receipt = WORK/f"tap_{tap}_{seed}.json"
    if receipt.exists():
        check(tap,seed)
        return seed,tap,0.
    start=perf_counter()
    e=L.env()
    e.reset(seed=0)
    v,n = TAPS[tap]
    original = int(np.argmin(abs(L.SPEEDS-v)))
    assert L.SPEEDS[original]==v
    groups=[]
    motions = [motion(tap,k) for k in range(16)]
    for j,(track,delta) in enumerate(zip(row["mu"],row["insert"])):
        M.restore(e,row["state"],row["recent"][j],track,delta)
        shots=[]
        for k,sequence in enumerate(motions):
            x = measure(e,row,j,sequence)
            np.testing.assert_array_equal(x["trace"][:n],row["trace"][j,original,:n])
            if k == original:
                np.testing.assert_array_equal(x["trace"],row["trace"][j,original])
            shots.append(x)
        groups.append(L.stack(shots))
    values = L.stack(groups)
    assert all(np.isfinite(x).all() for x in values.values())
    with file.open("xb") as dst:
        np.savez_compressed(dst,**values)
    info = dict(seed=seed,tap=tap,prefix=TAPS[tap],script=L.sha(__file__),protocol=L.sha(L.OUT/"servo.md"),
                inputs=L.sha(L.OUT/"load_train.json"),bank=L.sha(file),seconds=perf_counter()-start,shots=144)
    with receipt.open("x") as dst:
        json.dump(info,dst)
    return seed,tap,info["seconds"]


def check(tap,seed):
    file = WORK/f"tap_{tap}_{seed}.npz"
    rec = json.loads((WORK/f"tap_{tap}_{seed}.json").read_text())
    assert rec["seed"] == seed and rec["tap"]==tap
    assert rec["script"]==L.sha(__file__) and rec["protocol"]==L.sha(L.OUT/"servo.md")
    assert rec["inputs"]==L.sha(L.OUT/"load_train.json") and rec["bank"]==L.sha(file)
    return file,rec


def records(tap,seeds):
    packets=[]
    for seed in seeds:
        path,rec = check(tap,seed)
        with np.load(path,allow_pickle=False) as packet:
            packets.append(dict(recent=packet["trace"][:,0,TAPS[tap][1]-4:TAPS[tap][1],:6],
                                y=packet["success"],distance=packet["distance"],
                                violation=packet["violation"],effort=packet["effort"]))
    return L.stack(packets)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tap",type=int,choices=range(len(TAPS)))
    args=p.parse_args()
    start=perf_counter()
    samples=source("train")
    WORK.mkdir(exist_ok=True)
    tasks=[(subset(samples,i),k) for i in range(9 if args.tap is None else 96)
           for k in (range(len(TAPS)) if args.tap is None else (args.tap,))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,(seed,tap,duration) in enumerate(pool.map(bank,tasks),1):
            if i%6==0:
                print(i,seed,tap,round(duration,2),round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    main()
