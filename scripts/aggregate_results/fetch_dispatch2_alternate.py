"""Correct alternate schedule by using a rolling pair of four-bit measurements."""
import json
import numpy as np
from scripts.aggregate_results import fetch_dispatch2_stress as S

A,F=S.A,S.F


def choose(x,m):
    word = np.zeros(len(x),np.uint16)
    for step,j in enumerate(A.SCHEDULES["alternate"]):
        lot = step//4
        incoming = (x[:,j]%16).astype(np.uint16)
        low = word&15
        high = (word>>4)&15
        actions = [[],[(low,incoming,0)],[(incoming,high,2)],[(low,incoming,1),(high,incoming,3)]]
        for near,far,offset in actions[step%4]:
            val = np.rint(15*m[near,far]).astype(np.uint16)
            change = (val>(word>>12))|(step==1)
            word[change] = (word[change]&255)|np.uint16(256*(4*lot+offset))|(val[change]<<12)
        if step%4==0:
            word = (word&65280)|incoming
        elif step%4 in (1,2):
            word = (word&65295)|(incoming<<4)
    return (word>>8)&15


def direct(x,m):
    vals = np.rint(15*m[x[:,A.NEAR]%16,x[:,A.FAR]%16])
    order = (4*np.arange(4)[:,None]+[0,2,1,3]).ravel()
    return order[vals[:,order].argmax(1)]


def main():
    a,b=A.train()
    with np.load(F.WORK/"train.npz") as f:
        trace=f["trace"]
    speed=np.linalg.norm(trace[...,-1,6:9]-trace[...,-2,6:9],axis=-1)/.04
    a["speed"],b["speed"]=speed[:80],speed[80:]
    ca,cb,c=F.encode(a,b,4)[:3]
    results=[]
    for source in ("stress","coverage"):
        for item in json.loads((A.OUT/f"{source}.json").read_text())["results"]:
            if item["schedule"]!="alternate":
                continue
            args=item["goals"],item["radius"],item["speed"]
            x,y=A.assign(S.costs(b,*args),cb,128,72986)
            m=F.fitmap(ca,S.costs(a,*args),c).mean(-1)
            idx=choose(x,m)
            np.testing.assert_array_equal(idx,direct(x,m))
            reg=y[np.arange(len(x)),idx].reshape(len(cb),-1).mean(1)
            v={k:np.array(w) for k,w in item["families"].items() if not k.startswith("register_")
               and k not in ("lead","history","margin")}
            v["register"]=reg
            best=max([k for k in v if k not in ("state","full","reference")],key=lambda k:v[k].mean())
            v["lead"]=v["reference"]-v[best]
            results.append(dict(args=args,source=source,best=best,summary={k:F.paired(u) for k,u in v.items()},
                                families={k:u.tolist() for k,u in v.items()}))
    print(len(results),max(r["summary"]["lead"][0] for r in results))
    with (A.OUT/"alternate.json").open("x") as f:
        json.dump(dict(script=F.sha(__file__),plan=F.sha(A.OUT/"alternate.md"),results=results),f,allow_nan=False)


if __name__=="__main__":
    main()
