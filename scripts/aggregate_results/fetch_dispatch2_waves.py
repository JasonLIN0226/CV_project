"""Training-only comparison with late available mates per lot."""
import json
from time import perf_counter
import numpy as np
from sklearn.cluster import KMeans
from scripts.aggregate_results import fetch_dispatch2 as A
from scripts.aggregate_results import fetch_pairing_motion as M
F=A.F
ORDERS = {"near":[0,1,2,3,4,5,6,7], "mixed":[0,1,10,11,4,5,14,15], "far":[8,9,10,11,12,13,14,15]}


def registers(c,m,x,first,centers):
    result={}
    for kind in ("sensors","success","marginal"):
        codes,levels=[],[]
        for side,parts in enumerate([m,m.transpose(1,0,2)]):
            if kind=="sensors":
                features=centers
            elif kind=="marginal":
                features=parts[:16,16]
            else:
                features=parts[:16,:16].reshape(16,-1)
            w=np.bincount(c[:,side].ravel(),minlength=16)
            z=KMeans(2,n_init=10,random_state=17).fit(features,sample_weight=w).labels_
            codes.append(z)
            levels.append(np.stack([np.average(parts[:16,:16].mean(-1)[z==i],
                                                 axis=0,weights=w[z==i]) for i in [0,1]]))
        state=np.zeros(len(x),np.uint16)
        for j in first:
            state|=codes[j//8][x[:,j]%16].astype(np.uint16)<<(j%8)
        fresh=True
        for j in first:
            r=x[:,j^8]%16
            for i in (j&~1,j|1):
                idx=4*((j%8)//2)+(2*(i%2)+j%2 if j<8 else 2*(j%2)+i%2)
                assert set([i,j^8])==set([A.NEAR[idx],A.FAR[idx]])
                bit=(state>>(i%8))&1
                val=np.rint(15*levels[j//8][bit,r]).astype(np.uint16)
                take=(val>(state>>12))|fresh
                state[take]=(state[take]&255)|np.uint16(idx*256)|(val[take]<<12)
                fresh=False
        result[kind]=(state>>8)&15
    return result


def fitdata():
    q=M.load_motion("train")
    assert np.array_equal(q["seed"],np.arange(71200,71328))
    a,b=({k:v[i] for k,v in q.items()} for i in (slice(80),slice(80,None)))
    return a,b,F.encode(a,b,4)


def designs():
    for g in (.1,.14,.18,.2,.23,.26):
        for r in (.03,.05):
            for s in (.04,.06,.08,.12,.2):
                yield [[("b",g,r),("speed",s/2,s/2)]]
    for d in (.02,.04):
        for g in (.1,.15,.2,.25):
            yield [[("b",g-d,.04)],[("b",g+d,.04)]]
    for g in (.1,.15,.20,.25):
        for s in (.04,.06,.08):
            yield [[("b",g,.05),("speed",s/2,s/2)],[("b",g+.04,.05),("speed",s/2,s/2)]]
    for d in (.08,.1,.12):
        for g in (.1,.15,.2):
            yield [[("b",g,.05),("separation",d,.02)]]


def test_design(a,b,enc,design,reps=32):
    ca,cb,c=enc[:3]
    def target(q):
        valid=q["contact"][...,0]&~q["violation"]
        out=[(np.abs(M.features(q,d)).max(-1)<=1.)&valid for d in design]
        return np.stack(out,-1).astype(float)
    yt,yd=target(a),target(b)
    m=F.fitmap(ca,yt,c)
    x,y=A.assign(yd,cb,reps,72986)
    def score(z):
        return F.decisions(A.forecast(z,m),y).mean()
    recent=yd.mean()
    full=score(x)
    state=y.max(1).mean()
    terms=A.terminal(m)
    r=[]
    for key,first in ORDERS.items():
        order=first+[j^8 for j in first]
        z=x[:,order]
        plan=A.backup(terms,ca,order)
        reference=score(A.retain(z,plan))
        myopic=score(A.retain(z,[terms]*14))
        one=[A.backup(terms,ca,[0,0,0]+order[t+1:t+2])[0] for t in range(2,16)]
        look=score(A.retain(z,one))
        row=dict(order=key,reference=reference,myopic=myopic,look=look,recent=recent,full=full,state=state,
                 history=full-recent,margin=reference-.7*full-.3*recent)
        if row["history"]>.13 and row["margin"]>-.02 and reference-max(myopic,look)>.05:
            for name,pick in registers(ca,m,x,first,c).items():
                row[name]=y[np.arange(len(y)),pick].mean()
            row["lead"]=reference-max(row[k] for k in ("sensors","success","marginal","look","myopic"))
        r.append(dict(result=row,design=design))
    return r


def main():
    a,b,enc=fitdata()
    out=[]
    start=perf_counter()
    for design in designs():
        out.extend(test_design(a,b,enc,design))
    with (A.OUT/"waves.json").open("x") as f:
        json.dump(dict(plan=F.sha(A.OUT/"waves.md"),script=F.sha(__file__),results=out,
                       shared=F.sha(A.__file__),motion=F.sha(M.__file__),seconds=perf_counter()-start),f)
    for item in sorted(out,key=lambda z:-z["result"].get("lead",-100))[:10]:
        print(item["design"],item["result"]["order"],{k:round(100*v,1) for k,v in item["result"].items() if k!="order"})


if __name__=="__main__":
    main()
